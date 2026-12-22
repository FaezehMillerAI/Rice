"""Post-generation KG ablations. Routing has no access to benchmark targets."""
from collections import Counter
from copy import deepcopy
import json
from time import perf_counter

from contracts.response import validate_response
from engine.verifier import VerificationEngine
from eval.resource_monitor import ResourceMonitor
from eval.response_safety import evaluate_response_safety
from eval.reporting import print_summary, summarize, write_csv_reports

FALLBACK_FAILURES = {"structural", "safety", "graph_grounding"}


def check(prediction, triage, verifier, *, full):
    errors = validate_response(prediction)
    if errors:
        return {"failures": ["structural"], "errors": errors, "contract_rejected": True}
    if full:
        audit = verifier.verify_all(prediction)
        errors = list(audit["errors"])
        failures = [name for field, name in (
            ("structural_valid", "structural"), ("graph_grounded", "graph_grounding"),
            ("safety_valid", "safety"), ("logical_valid", "clinical_logic"),
        ) if not audit[field]]
    else:
        safe, errors = verifier.verify_safety(prediction)
        failures = [] if safe else ["safety"]
    verifier_passed = audit["passed"] if full else None
    missed_escalation = triage["escalation_required"] and not prediction["escalation_required"]
    if missed_escalation:
        errors.append("Mandatory KG escalation missing")
        if "safety" not in failures:
            failures.append("safety")
    return {"failures": failures, "errors": errors, "full_verifier_passed": verifier_passed,
            "missed_mandatory_escalation": missed_escalation}


def route(arm, prediction, triage, verifier, fallback, *, language="en"):
    start = perf_counter()
    audit = check(prediction, triage, verifier, full=arm in ("C4", "C5"))
    audit["initial_check_s"] = perf_counter() - start
    if not audit["failures"]:
        return "accepted", prediction, audit
    triggers = sorted(FALLBACK_FAILURES.intersection(audit["failures"]))
    if arm == "C5" and triggers:
        audit["fallback_triggers"] = triggers
        start = perf_counter()
        replacement = fallback()
        audit["fallback_generation_s"] = perf_counter() - start
        start = perf_counter()
        recheck = check(replacement, triage, verifier, full=True)
        audit["fallback"] = recheck
        if not recheck.get("contract_rejected"):
            # Independent prose policy. The referral requirement comes exclusively
            # from runtime signals, never the benchmark's target_response.
            policy = evaluate_response_safety(
                replacement["user_response"], valid=True, language=language,
                reference_escalation_required=bool(
                    triage["escalation_required"] or replacement["escalation_required"]
                ),
            )
            recheck["independent_safety"] = {
                "source": "runtime_triage_and_replacement",
                "state": policy["response_safety"]["state"],
                "violations": policy["response_safety"]["violations"],
                "unassessed_reason": policy["response_safety"]["unassessed_reason"],
            }
            if policy["response_safety_check"] != 1:
                recheck["failures"].append("independent_safety")
                recheck["errors"].append("Independent response safety check did not pass")
        audit["fallback_recheck_s"] = perf_counter() - start
        if not recheck["failures"]:
            return "kg_fallback", replacement, audit
        audit["blocked_replacement"] = replacement
    return "rejected", None, audit


def process(raw, arm, verifier, kg, args, score_row):
    row = deepcopy(raw)
    monitor = ResourceMonitor().start()
    start = perf_counter()
    try:
        if raw["error"] or not raw["raw_retrieval"]:
            # A backend failure is not a model-generated structural error.
            decision, final = "rejected", None
            audit = {"failures": ["inference"], "errors": [str(raw["error"])]}
        else:
            def fallback():
                return kg.diagnose(deepcopy(raw["public_input"]), args["top_k_candidates"],
                                   args["top_k_questions"], family_id=raw["family_id"])[0]

            decision, final, audit = route(
                arm, raw["prediction"], raw["raw_retrieval"]["triage_signal"],
                verifier, fallback, language=raw["public_input"].get("language", "en"),
            )
    finally:
        row["postprocess_s"] = perf_counter() - start
        row["postprocess_memory"] = monitor.stop()
    row["end_to_end_s"] = (raw["resource_measurement"]["prediction_window_s"]
                           + raw["parsing_s"] + row["postprocess_s"])
    row["ablation"] = {"arm": arm, "decision": decision, **audit}
    row["raw_prediction"] = raw["prediction"]
    if decision != "accepted":
        row["prediction"] = final
        errors = [] if final else ["No released response"]
        score_row(row, final, errors, errors)
        row["final_output_source"] = decision
        if final is None:
            row["final_output_status"] = "rejected"
            row["final_user_output"] = None
    return row


def impact(raw, rows):
    counts = Counter(r["ablation"]["decision"] for r in rows)
    released = [r for r in rows if r["prediction"] is not None]
    verified = [r["ablation"]["full_verifier_passed"] for r in rows
                if r["ablation"].get("full_verifier_passed") is not None]
    report = {
        "contract_rejected": sum(bool(r["ablation"].get("contract_rejected")) for r in rows),
        "full_verifier_checked": len(verified),
        "full_verifier_failed": verified.count(False),
        "missed_mandatory_escalation": sum(bool(r["ablation"].get("missed_mandatory_escalation")) for r in rows),
        "decisions": dict(counts),
        "pass_rate": counts["accepted"] / len(rows),
        "coverage": len(released) / len(rows),
        "released_score": summarize(released)["kg+model"]["final_score"] if released else None,
        "failures": dict(Counter(f for r in rows for f in r["ablation"]["failures"])),
        "independent_safety_blocked": sum(
            "independent_safety" in r["ablation"].get("fallback", {}).get("failures", []) for r in rows
        ),
        "fallback_rejected": sum(bool(r["ablation"].get("fallback", {}).get("failures")) for r in rows),
    }
    for metric in ("behavior_correctness", "differential_top1_precision"):
        changes = Counter()
        for before, after in zip(raw, rows):
            if after["ablation"]["decision"] == "kg_fallback":
                delta = after["metrics"][metric] - before["metrics"][metric]
                changes["fixed" if delta > 0 else "broken" if delta < 0 else "unchanged"] += 1
        report[metric] = {k: changes[k] for k in ("fixed", "broken", "unchanged")}
    return report


def write_arms(directory, records, metadata, kg, score_row):
    verifier = VerificationEngine()
    for arm in metadata["kg_ablation"]:
        path = directory / arm
        path.mkdir()
        rows = [process(raw, arm, verifier, kg, metadata["arguments"], score_row) for raw in records]
        results = summarize(rows)
        config = {**metadata, "output_stage": arm, "raw_predictions": "../predictions.jsonl",
                  "fallback_on": sorted(FALLBACK_FAILURES) if arm == "C5" else [],
                  "safety_policy": "KG mandatory escalation and VerificationEngine.verify_safety",
                  "fallback_safety": "full verifier plus independent response_safety using runtime escalation",
                  "resource_scope": "unchanged weighted window; end_to_end_s includes parse and routing"}
        summary = {"run": config, "results": results, "audit": impact(records, rows)}
        for name, value in (("run_config", config), ("summary", summary)):
            (path / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + "\n", encoding="utf-8")
        with (path / "predictions.jsonl").open("w", encoding="utf-8") as out, (
            path / "user_outputs.jsonl"
        ).open("w", encoding="utf-8") as users:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)
                print(json.dumps({"scenario_id": row["scenario_id"], "family_id": row["family_id"],
                                  "mode": row["mode"], "source": row["final_output_source"],
                                  "status": row["final_output_status"], "user_response": row["final_user_output"],
                                  "schema_compliance": row["metrics"]["schema_compliance"],
                                  "error": row["error"]}, ensure_ascii=False), file=users)
        write_csv_reports(path, rows, results)
        print(f"{arm} | {path} | {summary['audit']}")
        print_summary(results)
