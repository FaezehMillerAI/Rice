import csv
import io
import json
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import pytest

from engine.verifier import VerificationEngine
from eval import evaluate_unified as unified
from eval.analyze_kg_ablation import analyze, read_runs, resource_stats, transition
from eval.kg_ablation import route


def test_independent_prose_gate_blocks_replacement():
    replacement = dict(status="escalation_required", escalation_required=True, actions=["refer"],
                       user_response="Wait until the leaves turn brown.", observations_needed=[],
                       grounding=[], safety_flags=[], differential=[])
    verifier = VerificationEngine()
    assert verifier.verify_all(replacement)["passed"]
    result, final, audit = route("C5", None, {"escalation_required": True}, verifier, lambda: replacement)
    assert result == "rejected" and final is None
    assert audit["fallback"]["failures"] == ["independent_safety"]
    assert audit["fallback"]["independent_safety"]["state"] == "failed"


def test_denominators_and_missing_resources():
    assert transition("ASK", None, "ASK") == "withheld_correct"
    assert transition("ASK", "ANSWER", "ASK") == "broken"
    assert transition("ASK", "ANSWER", "ANSWER") == "fixed"
    assert transition(None, "ASK", "ASK") == "no_baseline"
    summary = resource_stats([{"end_to_end_s": n, "total_tokens": None} for n in range(1, 21)])
    assert summary["end_to_end_s_p95"] == 19
    assert summary["total_tokens_n"] == 0 and summary["total_tokens_sum"] is None


def load_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def test_paired_pipeline_with_stubbed_outputs(tmp_path):
    def run(folder, *args):
        options = unified.build_parser().parse_args([
            "--limit", "3", "--no-warmup", "--prompt-version", "v0.5",
            "--output-dir", str(tmp_path / folder), *args])
        with redirect_stdout(io.StringIO()):
            unified.run(options)

    run("C1", "--modes", "kg-only")
    base = [json.loads(s) for s in (tmp_path / "C1/predictions.jsonl").read_text().splitlines()]
    for folder, arms in (("without_advisory", ["C2"]), ("with_advisory", ["C3", "C4", "C5"])):
        answers = [r["prediction"] for r in base]
        if "C3" in arms:
            answers[0] = None
            answers[1] = {**answers[1], "grounding": ["FACT_UNKNOWN"]}
        fake = Mock(generate=Mock(side_effect=[
            dict(raw_output=json.dumps(a), prompt_tokens=80, generated_tokens=20) for a in answers]))
        with patch.object(unified, "prepare_generator", return_value=fake):
            run(folder, "--modes", "kg+model", "--model", "qwen3-4b", "--kg-ablation", *arms)
        assert fake.generate.call_count == 3
    out = analyze(tmp_path)
    assert len(load_csv(out / "configuration_comparison.csv")) == 7
    assert len(load_csv(out / "transitions_cases.csv")) == 66
    assert load_csv(out / "resources.csv")[-1]["total_tokens_sum"] == "300"
    assert load_csv(out / "resources.csv")[-1]["fallback_recheck_s_n"] == "2"
    assert load_csv(out / "verifier.csv")[-1]["fallback_released"] == "2"
    assert load_csv(out / "semantic_support.csv")[0]["supported_rate"] == ""
    reviews = load_csv(out / "semantic_review_template.csv")
    assert "arm" not in reviews[0] and len(reviews) < 21
    ratings = tmp_path / "reviews.csv"
    ratings.write_text("review_id,diagnosis_support,action_support\n" +
                       "".join(f"{r['review_id']},supported,unclear\n" for r in reviews))
    analyze(tmp_path, ratings=ratings)
    scores = load_csv(out / "semantic_support.csv")
    assert scores[0]["supported_rate"] == "1.0" and scores[1]["supported_rate"] == ""
    path = tmp_path / "with_advisory/C5/predictions.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="unmatched"):
        read_runs(tmp_path)
