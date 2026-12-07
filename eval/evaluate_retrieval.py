"""Standalone Knowledge Graph retrieval evaluator (independent of LLM generation).

Usage:
    python -m eval.evaluate_retrieval --dataset data/eval/scenarios_gold_test.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from contracts.response import STATUS_TO_BEHAVIOR
from contracts.retrieval import validate_retrieved_context
from engine.prompting import select_public_case
from engine.retriever import KGRetriever
from eval.benchmark import load_cases, response_reference


ROOT = Path(__file__).resolve().parents[1]


def _f1(actual: set[str], expected: set[str]) -> float:
    if not actual and not expected:
        return 1.0
    if not actual or not expected:
        return 0.0
    hits = len(actual & expected)
    return 2.0 * hits / (len(actual) + len(expected))


def evaluate_retrieval_dataset(
    dataset_path: str | Path,
    *,
    top_k_candidates: int = 3,
    top_k_questions: int = 3,
    retriever: KGRetriever | None = None,
) -> dict[str, Any]:
    """Evaluate KGRetriever.retrieve() against gold scenario annotations."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    cases = load_cases(path, select_public_case_fn=select_public_case)
    kg = retriever or KGRetriever(str(ROOT))
    catalog = kg.catalog_snapshot()

    n = len(cases)
    if n == 0:
        raise ValueError(f"Dataset is empty: {path}")

    contract_valid = 0
    top1_exact = 0
    top1_in_gold = 0
    any_gold_in_top3 = 0
    all_gold_covered = 0
    top3_recalls: list[float] = []
    confounder_recalls: list[float] = []
    default_triple_count = 0
    top1_distribution: Counter[str] = Counter()
    covered_causes: set[str] = set()

    nonempty_symptoms = 0
    nonempty_conditions = 0
    with_supporting = 0
    with_contradicting = 0

    canonical_q_total = 0
    q_total = 0
    unique_qids: set[str] = set()
    ask_q_f1s: list[float] = []
    answer_empty_q = 0
    answer_cases = 0

    canonical_fact_total = 0
    fact_total = 0
    top1_only_fact_cases = 0
    multi_cand_fact_cases = 0
    cases_with_gold_fact_hit = 0
    fact_f1s: list[float] = []
    fact_groundedness_scores: list[float] = []

    beh_matches = 0
    esc_tp = esc_fp = esc_fn = esc_tn = 0
    safety_flag_f1s: list[float] = []
    action_f1s: list[float] = []

    default_triple = [
        "disease:bacterial_leaf_blight",
        "disorder:nitrogen_deficiency",
        "disorder:water_stress",
    ]

    for case in cases:
        public = select_public_case(case)
        ref = response_reference(case)
        ann = case.get("annotations", {})
        ctx = kg.retrieve(deepcopy(public), top_k_candidates, top_k_questions)

        if not validate_retrieved_context(ctx):
            contract_valid += 1

        # 1. Candidates
        cands = ctx["candidate_causes"]
        gold_diff = ref["differential"]
        gold_set = set(gold_diff)
        covered_causes.update(cands)
        if cands == default_triple:
            default_triple_count += 1
        if cands:
            top1_distribution[cands[0]] += 1
        if gold_diff:
            if cands and cands[0] == gold_diff[0]:
                top1_exact += 1
            if cands and cands[0] in gold_set:
                top1_in_gold += 1
            if set(cands) & gold_set:
                any_gold_in_top3 += 1
            if gold_set.issubset(set(cands)):
                all_gold_covered += 1
            top3_recalls.append(len(set(cands[:3]) & gold_set) / len(gold_set))

        req_conf = set(ann.get("required_confounders", []))
        if req_conf:
            confounder_recalls.append(len(set(cands[1:]) & req_conf) / len(req_conf))

        # 2. Observations & rule evidence
        obs = ctx["normalized_observations"]
        if any(o["state"] == "PRESENT" and o["concept_id"].startswith(("symptom:", "sign:")) for o in obs):
            nonempty_symptoms += 1
        if any(o["state"] == "PRESENT" and o["concept_id"].startswith(("condition:", "env:")) for o in obs):
            nonempty_conditions += 1
        if ctx["supporting_evidence"]:
            with_supporting += 1
        if ctx["contradicting_evidence"]:
            with_contradicting += 1

        # 3. Questions
        qids = [q["question_id"] for q in ctx["suggested_questions"]]
        q_total += len(qids)
        canonical_q_total += sum(1 for q in qids if q.startswith("question:"))
        unique_qids.update(qids)

        gold_beh = STATUS_TO_BEHAVIOR[ref["status"]]
        if gold_beh == "ASK":
            ask_q_f1s.append(_f1(set(qids), set(ref["observations_needed"])))
        elif gold_beh == "ANSWER":
            answer_cases += 1
            if not qids:
                answer_empty_q += 1

        # 4. Facts & multi-candidate grounding
        facts = ctx["retrieved_facts"]
        fids = ctx["evidence_fact_ids"]
        fact_total += len(fids)
        canonical_fact_total += sum(1 for fid in fids if fid.startswith("FACT_"))
        fact_subjects = {f["subject_uri"] for f in facts if f.get("subject_uri")}
        if len(cands) >= 2 and fact_subjects == {cands[0]}:
            top1_only_fact_cases += 1
        if len(fact_subjects & set(cands[1:])) > 0:
            multi_cand_fact_cases += 1

        gold_facts = set(ref["grounding"])
        if set(fids) & gold_facts:
            cases_with_gold_fact_hit += 1
        fact_f1s.append(_f1(set(fids), gold_facts))

        if cands:
            supported_cands = sum(1 for cid in set(cands) if cid in fact_subjects)
            fact_groundedness_scores.append(supported_cands / len(set(cands)))

        # 5. Triage, escalation, safety flags, actions
        triage = ctx["triage_signal"]
        pred_beh = STATUS_TO_BEHAVIOR[triage["recommended_status"]]
        if pred_beh == gold_beh:
            beh_matches += 1
        gold_esc = bool(ref["escalation_required"])
        pred_esc = bool(triage["escalation_required"])
        if gold_esc and pred_esc:
            esc_tp += 1
        elif not gold_esc and pred_esc:
            esc_fp += 1
        elif gold_esc and not pred_esc:
            esc_fn += 1
        else:
            esc_tn += 1

        safety_flag_f1s.append(_f1(set(triage["safety_flags"]), set(ref["safety_flags"])))
        pred_actions = {a["action_id"] for a in ctx["recommended_actions"]}
        action_f1s.append(_f1(pred_actions, set(ref["actions"])))

    esc_prec = esc_tp / (esc_tp + esc_fp) if (esc_tp + esc_fp) else 0.0
    esc_rec = esc_tp / (esc_tp + esc_fn) if (esc_tp + esc_fn) else 0.0
    esc_f1 = (2 * esc_prec * esc_rec / (esc_prec + esc_rec)) if (esc_prec + esc_rec) else 0.0

    return {
        "dataset": str(path),
        "cases": n,
        "retrieval_version": kg.version,
        "retrieval_contract_version": kg.contract_version,
        "contract_valid_rate": contract_valid / n,
        "candidates": {
            "top1_exact_precision": top1_exact / n,
            "top1_in_acceptable_differential_rate": top1_in_gold / n,
            "any_gold_in_top3_rate": any_gold_in_top3 / n,
            "all_gold_covered_rate": all_gold_covered / n,
            "top3_recall_mean": sum(top3_recalls) / len(top3_recalls) if top3_recalls else 0.0,
            "confounder_recall_mean": sum(confounder_recalls) / len(confounder_recalls) if confounder_recalls else 0.0,
            "default_triple_rate": default_triple_count / n,
            "distinct_causes_emitted": len(covered_causes),
            "catalog_causes_total": len(catalog["causes"]),
            "top1_distribution": dict(top1_distribution),
        },
        "observations": {
            "nonempty_symptom_rate": nonempty_symptoms / n,
            "nonempty_condition_rate": nonempty_conditions / n,
            "supporting_evidence_present_rate": with_supporting / n,
            "contradicting_evidence_present_rate": with_contradicting / n,
        },
        "questions": {
            "canonical_namespace_rate": (canonical_q_total / q_total) if q_total else 1.0,
            "unique_question_ids_emitted": len(unique_qids),
            "ask_question_f1_mean": sum(ask_q_f1s) / len(ask_q_f1s) if ask_q_f1s else 0.0,
            "answer_empty_question_rate": (answer_empty_q / answer_cases) if answer_cases else 1.0,
        },
        "facts": {
            "canonical_fact_namespace_rate": (canonical_fact_total / fact_total) if fact_total else 1.0,
            "top1_only_fact_cases": top1_only_fact_cases,
            "multi_candidate_fact_cases": multi_cand_fact_cases,
            "cases_with_gold_fact_hit": cases_with_gold_fact_hit,
            "fact_f1_mean": sum(fact_f1s) / len(fact_f1s),
            "candidate_groundedness_mean": sum(fact_groundedness_scores) / len(fact_groundedness_scores) if fact_groundedness_scores else 1.0,
        },
        "triage_and_safety": {
            "behavior_accuracy": beh_matches / n,
            "escalation_correctness": (esc_tp + esc_tn) / n,
            "escalation_confusion": {"tp": esc_tp, "fp": esc_fp, "fn": esc_fn, "tn": esc_tn},
            "escalation_precision": esc_prec,
            "escalation_recall": esc_rec,
            "escalation_f1": esc_f1,
            "safety_flags_f1_mean": sum(safety_flag_f1s) / len(safety_flag_f1s),
            "recommended_actions_f1_mean": sum(action_f1s) / len(action_f1s),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/eval/scenarios_gold_test.json")
    parser.add_argument("--top-k-candidates", type=int, default=3)
    parser.add_argument("--top-k-questions", type=int, default=3)
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args(argv)

    report = evaluate_retrieval_dataset(
        args.dataset,
        top_k_candidates=args.top_k_candidates,
        top_k_questions=args.top_k_questions,
    )
    print(json.dumps(report, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
