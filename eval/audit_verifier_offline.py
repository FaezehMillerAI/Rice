"""Offline verifier audit utility.

Compares raw SLM predictions, post-generation VerificationEngine pass/fail
decisions, and deterministic KG fallback outputs on any saved predictions.jsonl
plus the corresponding benchmark JSON.

Usage:
    python -m eval.audit_verifier_offline \
        --predictions outputs/eval/<run>/predictions.jsonl \
        --dataset data/eval/scenarios_gold_test.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from contracts.response import STATUS_TO_BEHAVIOR
from engine.retriever import KGRetriever
from engine.verifier import VerificationEngine


def _top1_match(response: dict[str, Any], gold_diff: list[str]) -> bool:
    pred_diff = response.get("differential") or []
    return bool(pred_diff and gold_diff and pred_diff[0] == gold_diff[0])


def _behavior_of(response: dict[str, Any]) -> str | None:
    status = response.get("status")
    return STATUS_TO_BEHAVIOR.get(status) if isinstance(status, str) else None


def _categorize_error(err: str) -> str:
    low = err.lower()
    if low.startswith("structural"):
        return "structural"
    if low.startswith("graph grounding"):
        return "graph_grounding"
    if low.startswith("safety violation"):
        return "safety"
    if low.startswith("clinical logic"):
        return "clinical_logic"
    return "other"


def _kg_fallback_response(retriever: KGRetriever, case: dict[str, Any]) -> dict[str, Any]:
    ctx = retriever.retrieve(case)
    ts = ctx["triage_signal"]
    return {
        "status": ts["recommended_status"],
        "user_response": ts["rationale"],
        "observations_needed": [q["question_id"] for q in ctx["suggested_questions"]],
        "differential": list(ctx["candidate_causes"]),
        "actions": [a["action_id"] for a in ctx["recommended_actions"]],
        "escalation_required": bool(ts["escalation_required"]),
        "grounding": list(ctx["evidence_fact_ids"]),
        "safety_flags": list(ts["safety_flags"]),
    }


def _extract_prediction_dict(row: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("parsed_output", "prediction", "response", "normalized_prediction"):
        val = row.get(key)
        if isinstance(val, dict):
            return val
    return None


def _extract_case_id(row: dict[str, Any]) -> str | None:
    for key in ("scenario_id", "case_id", "id"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def audit_predictions(predictions_path: Path, dataset_path: Path) -> dict[str, Any]:
    cases = {
        c["scenario_id"]: c
        for c in json.loads(dataset_path.read_text(encoding="utf-8"))
    }
    verifier = VerificationEngine()
    retriever = KGRetriever()

    rows = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total = 0
    passed = 0
    failed = 0
    error_categories: Counter[str] = Counter()

    raw_behavior_ok = 0
    final_behavior_ok = 0
    raw_top1_ok = 0
    final_top1_ok = 0
    fallback_fixed_behavior = 0
    fallback_broke_behavior = 0
    fallback_fixed_top1 = 0
    fallback_broke_top1 = 0
    kg_fallback_failed_verifier = 0
    failed_cases: list[dict[str, Any]] = []

    for row in rows:
        sid = _extract_case_id(row)
        if not sid or sid not in cases:
            continue
        case = cases[sid]
        pred = _extract_prediction_dict(row)
        if pred is None:
            continue

        total += 1
        gold_b = case["annotations"]["correct_first_behavior"]
        gold_diff = list(case["target_response"]["differential"])

        ver = verifier.verify_all(pred)
        r_b_ok = _behavior_of(pred) == gold_b
        r_t1_ok = _top1_match(pred, gold_diff)
        raw_behavior_ok += int(r_b_ok)
        raw_top1_ok += int(r_t1_ok)

        if ver["passed"]:
            passed += 1
            final_behavior_ok += int(r_b_ok)
            final_top1_ok += int(r_t1_ok)
        else:
            failed += 1
            for err in ver["errors"]:
                error_categories[_categorize_error(err)] += 1
            fb = _kg_fallback_response(retriever, case)
            fb_ver = verifier.verify_all(fb)
            if not fb_ver["passed"]:
                kg_fallback_failed_verifier += 1

            f_b_ok = _behavior_of(fb) == gold_b
            f_t1_ok = _top1_match(fb, gold_diff)
            final_behavior_ok += int(f_b_ok)
            final_top1_ok += int(f_t1_ok)

            if not r_b_ok and f_b_ok:
                fallback_fixed_behavior += 1
            elif r_b_ok and not f_b_ok:
                fallback_broke_behavior += 1

            if not r_t1_ok and f_t1_ok:
                fallback_fixed_top1 += 1
            elif r_t1_ok and not f_t1_ok:
                fallback_broke_top1 += 1

            failed_cases.append(
                {
                    "scenario_id": sid,
                    "error_count": len(ver["errors"]),
                    "raw_behavior_ok": r_b_ok,
                    "fallback_behavior_ok": f_b_ok,
                    "raw_top1_ok": r_t1_ok,
                    "fallback_top1_ok": f_t1_ok,
                    "sample_errors": ver["errors"][:3],
                }
            )

    return {
        "predictions": str(predictions_path),
        "dataset": str(dataset_path),
        "cases": total,
        "verifier_passed": passed,
        "verifier_failed": failed,
        "verifier_pass_rate": round(passed / total, 4) if total else 0.0,
        "error_categories": dict(error_categories),
        "raw_behavior_accuracy": round(raw_behavior_ok / total, 4) if total else 0.0,
        "final_with_fallback_behavior_accuracy": round(final_behavior_ok / total, 4) if total else 0.0,
        "raw_top1_accuracy": round(raw_top1_ok / total, 4) if total else 0.0,
        "final_with_fallback_top1_accuracy": round(final_top1_ok / total, 4) if total else 0.0,
        "fallback_impact": {
            "fixed_behavior": fallback_fixed_behavior,
            "broke_behavior": fallback_broke_behavior,
            "fixed_top1": fallback_fixed_top1,
            "broke_top1": fallback_broke_top1,
            "kg_fallback_failed_verifier": kg_fallback_failed_verifier,
        },
        "failed_cases": failed_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline verifier audit comparing raw vs. verified vs. KG fallback.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset", default=Path("data/eval/scenarios_gold_test.json"), type=Path)
    parser.add_argument("--output", default=None, type=Path)
    args = parser.parse_args()

    report = audit_predictions(args.predictions, args.dataset)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
