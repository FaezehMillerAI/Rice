import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engine.verifier import VerificationEngine
from eval import evaluate_unified as unified
from eval.kg_ablation import route


def response(**changes):
    return dict({
        "status": "needs_more_information", "user_response": "Do you see lesions?",
        "observations_needed": ["question:lesion_presence"], "differential": [],
        "actions": [], "grounding": [], "escalation_required": False, "safety_flags": [],
    }, **changes)


def test_gate_and_selective_fallback():
    verifier = VerificationEngine()
    fallback = Mock(return_value=response())
    triage = {"escalation_required": False}
    invalid = response(grounding=["FACT_MISSING"])
    assert route("C3", invalid, triage, verifier, fallback)[0] == "accepted"
    assert route("C4", invalid, triage, verifier, fallback)[0] == "rejected"
    logic = response(actions=["spray"])
    assert route("C5", logic, triage, verifier, fallback)[0] == "rejected"
    fallback.assert_not_called()
    decision, final, audit = route("C5", invalid, triage, verifier, fallback)
    assert audit["failures"] == ["graph_grounding"]
    assert decision == "kg_fallback" and final == response()
    fallback.return_value = invalid
    assert route("C5", None, triage, verifier, fallback)[:2] == ("rejected", None)


@pytest.mark.parametrize("arm", ["C2", "C3", "C4", "C5"])
def test_mandatory_escalation_survives_every_arm(arm):
    output = route(arm, response(), {"escalation_required": True}, VerificationEngine(), response)
    assert output[:2] == ("rejected", None)
    assert "safety" in output[2]["failures"]


@pytest.mark.parametrize("malformed", ["broken JSON", "```json\n" + json.dumps(response()) + "\n```"])
def test_unified_shared_generation(tmp_path, malformed):
    prompts = []
    for arms in (["C2"], ["C3", "C4", "C5"]):
        path = tmp_path / arms[0]
        args = unified.build_parser().parse_args([
            "--modes", "kg+model", "--model", "qwen3-4b", "--no-warmup",
            "--dataset", "data/eval/dev_benchmark.json", "--limit", "2",
            "--output-dir", str(path), "--kg-ablation", *arms,
        ])
        generator = SimpleNamespace(generate=Mock(side_effect=[
            {"raw_output": malformed}, {"raw_output": json.dumps(response())}]))
        with patch.object(unified, "prepare_generator", return_value=generator), redirect_stdout(io.StringIO()):
            unified.run(args)
        assert generator.generate.call_count == 2
        raw = json.loads((path / "predictions.jsonl").read_text().splitlines()[0])
        assert raw["prediction_input"] == malformed
        assert raw["output_normalization"] == {"method": "none", "applied": False}
        assert raw["prediction"] is None and raw["metrics"]["final_score"] == 0
        assert json.loads((path / "run_config.json").read_text())["scoring"]["prediction_normalization"] == "none"
        message = generator.generate.call_args_list[0].args[0][1]["content"]
        prompts.append(json.loads(message.split("retrieved context:\n")[1]))
        for arm in arms:
            rows = [json.loads(line) for line in (path / arm / "predictions.jsonl").read_text().splitlines()]
            audit = json.loads((path / arm / "summary.json").read_text())["audit"]
            assert audit["contract_rejected"] == 1
            assert audit["full_verifier_checked"] == (1 if arm in ("C4", "C5") else 0)
            assert audit["full_verifier_failed"] == 0
            assert rows[0]["raw_output"] == malformed
            assert rows[0]["ablation"]["failures"] == ["structural"]
            if arm == "C5":
                assert rows[0]["final_output_source"] == "kg_fallback"
                assert rows[0]["metrics"]["final_score"] > 0
            else:
                assert rows[0]["final_user_output"] is None
                assert rows[0]["metrics"]["final_score"] == 0
            assert rows[1]["final_output_source"] == "model_generated"
            assert rows[1]["prediction"] == response()
    assert set(prompts[0]["triage_signal"]) == {"escalation_required", "safety_flags"}
    for key in ("recommended_status", "confidence", "rationale"):
        del prompts[1]["triage_signal"][key]
    assert prompts[0] == prompts[1]
