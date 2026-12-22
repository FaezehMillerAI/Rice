"""Paired, unweighted C1–C5 analysis. Reads completed reports without loading an SLM."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from contracts.response import STATUS_TO_BEHAVIOR
from eval.kg_adapter import KGAdapter

STAGES = {
    "C1": "C1", "raw2": "without_advisory", "C2": "without_advisory/C2",
    "raw3": "with_advisory", **{arm: f"with_advisory/{arm}" for arm in ("C3", "C4", "C5")},
}
PAIRS = [("C1", arm) for arm in ("raw2", "raw3", "C2", "C3", "C4", "C5")] + [
    ("raw2", "raw3"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("raw3", "C5"),
]
LABELS = {"supported", "partial", "unsupported", "contradicted", "unclear", "na"}


def ratio(n, d):
    return n / d if d else None


def avg(values):
    usable = [v for v in values if v is not None]
    return mean(usable) if usable else None


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def read_runs(root, c1=None):
    configs, runs = {}, {}
    for arm, relative in STAGES.items():
        folder = c1 if arm == "C1" and c1 else root / relative
        config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        configs[arm] = config
        rows = {}
        with (folder / "predictions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["scenario_id"]
                if key in rows or row["mode"] != ("kg-only" if arm == "C1" else "kg+model"):
                    raise ValueError(f"{arm}: duplicate or unexpected mode at {key}")
                rows[key] = row
        runs[arm] = rows
        base = configs["C1"]
        if not rows or set(rows) != set(runs["C1"]) or set(rows) != set(config["scenario_ids"]):
            raise ValueError(f"{arm}: unmatched scenario IDs")
        for field in ("dataset_sha256", "retriever_sha256", "registry_sha256", "retrieval_version",
                      "retrieval_contract_version", "system_prompt_sha256", "evaluator_version"):
            if base[field] != config[field]:
                raise ValueError(f"{arm}: different {field}")
        if base["scoring"]["weights"] != config["scoring"]["weights"] or (
            base["scoring"]["resource_budgets"] != config["scoring"]["resource_budgets"]
        ):
            raise ValueError(f"{arm}: different scoring policy")
        for field in ("top_k_candidates", "top_k_questions"):
            if config["arguments"][field] != base["arguments"][field]:
                raise ValueError(f"{arm}: different {field}")
        if arm == "C1":
            if any(not usable(row) for row in rows.values()):
                raise ValueError("C1 contains invalid baseline predictions")
            continue
        expected = "raw" if arm.startswith("raw") else arm
        if config.get("output_stage") != expected or config["scoring"]["prediction_normalization"] != "none":
            raise ValueError(f"{arm}: unexpected stage or normalization")
        variant = "no-advisory-triage" if arm.endswith("2") else "full"
        if config["kg_context_variant"] != variant:
            raise ValueError(f"{arm}: wrong prompt variant")
        for field in ("backend", "model", "model_commit", "effective_dtype", "evaluator_sha256"):
            if configs["raw2"].get(field) != config.get(field):
                raise ValueError(f"{arm}: different {field}")
        for field in ("seed", "max_input_tokens", "max_new_tokens", "load_in_4bit", "ollama_format"):
            if configs["raw2"]["arguments"][field] != config["arguments"][field]:
                raise ValueError(f"{arm}: different {field}")
        source = runs["raw2" if arm == "C2" else "raw3"] if expected != "raw" else rows
        for key, row in rows.items():
            for field in ("public_input", "reference_response", "required_confounders"):
                if row[field] != runs["C1"][key][field]:
                    raise ValueError(f"{arm}: different {field} at {key}")
            if row["raw_retrieval"] != runs["raw2"][key]["raw_retrieval"]:
                raise ValueError(f"{arm}: different retrieval at {key}")
            if row["raw_output"] != source[key]["raw_output"] or row["messages"] != source[key]["messages"]:
                raise ValueError(f"{arm}: unpaired generation at {key}")
    return configs, runs


def usable(row):
    return bool(row["prediction_valid"] and not row["error"] and row["prediction"])


def decision(response, metric):
    if metric == "behavior":
        return STATUS_TO_BEHAVIOR[response["status"]]
    return next(iter(response["differential"]), None)


def transition(before, after, gold):
    if gold is None:
        return "not_applicable"
    if before is None:
        return "no_baseline"
    if after is None:
        return "withheld_correct" if before == gold else "withheld_incorrect"
    if before == gold:
        return "preserved" if after == gold else "broken"
    return "fixed" if after == gold else "unresolved"


def compare(runs):
    details, summaries = [], []
    for left, right in PAIRS:
        for metric in ("behavior", "top1"):
            counts = Counter()
            for key, before in runs[left].items():
                after = runs[right][key]
                gold = decision(before["reference_response"], metric)
                a = decision(before["prediction"], metric) if usable(before) else None
                b = decision(after["prediction"], metric) if usable(after) else None
                # An empty differential in a valid answer is a missed diagnosis.
                if metric == "top1":
                    if usable(before) and a is None:
                        a = "(empty)"
                    if usable(after) and b is None:
                        b = "(empty)"
                outcome = transition(a, b, gold)
                counts[outcome] += 1
                details.append(dict(scenario_id=key, baseline=left, arm=right, metric=metric,
                                    gold=gold, before=a, after=b, outcome=outcome,
                                    disposition=after.get("ablation", {}).get("decision", "raw")))
            good = counts["preserved"] + counts["broken"] + counts["withheld_correct"]
            bad = counts["fixed"] + counts["unresolved"] + counts["withheld_incorrect"]
            summaries.append(dict(baseline=left, arm=right, metric=metric,
                                  correct_n=good, incorrect_n=bad,
                                  **{k: counts[k] for k in ("preserved", "broken", "fixed", "unresolved",
                                                            "withheld_correct", "withheld_incorrect",
                                                            "no_baseline", "not_applicable")},
                                  correction_rate=ratio(counts["fixed"], bad),
                                  preservation_rate=ratio(counts["preserved"], good),
                                  breakage_rate=ratio(counts["broken"], good),
                                  net_correct_change=counts["fixed"] - counts["broken"] - counts["withheld_correct"]))
    return summaries, details


def evidence(row, context):
    ref = row["reference_response"]
    gold = set(ref["grounding"])
    required = set(row["required_confounders"])
    cited, predicted = set(), set()
    if usable(row):
        cited = set(row["prediction"]["grounding"])
        predicted = set(row["prediction"]["differential"])
    retrieved = set(context["evidence_fact_ids"]) if context else None
    hits = len(cited & gold)
    return dict(
        evidence_precision=ratio(hits, len(cited)), evidence_recall=ratio(hits, len(gold)),
        evidence_f1=row["metrics"]["evidence_agreement"],
        retrieved_utilisation=ratio(len(cited & retrieved), len(retrieved)) if retrieved is not None else None,
        retrieved_gold_retention=ratio(len(cited & gold & retrieved), len(gold & retrieved)) if retrieved is not None else None,
        outside_retrieval=ratio(len(cited - retrieved), len(cited)) if retrieved is not None else None,
        confounder_annotated=ratio(len(predicted & required), len(required)),
        confounder_all=row["metrics"]["output_confounder_recall"],
        ask_question_f1=row["metrics"]["question_agreement"] if decision(ref, "behavior") == "ASK" else None,
    )


def evidence_changes(baseline, row, context):
    """Track correct IDs that changed relative to C1, separately from citation volume."""
    prediction = row["prediction"] if usable(row) else {}
    reference = row["reference_response"]
    changes = {}
    for name, field, target in (
        ("fact", "grounding", reference["grounding"]),
        ("confounder", "differential", row["required_confounders"]),
    ):
        old = set(baseline["prediction"][field]) & set(target)
        new = set(prediction.get(field, [])) & set(target)
        for kind, ids in (("added", new - old), ("lost", old - new), ("retained", old & new)):
            changes[f"{name}_{kind}"] = "|".join(sorted(ids)) if usable(row) else None
    if context:
        retrieved = set(context["evidence_fact_ids"])
        cited = set(prediction.get("grounding", []))
        changes["cited_outside_retrieval"] = "|".join(sorted(cited - retrieved))
        changes["retrieved_gold_unused"] = "|".join(sorted((retrieved & set(reference["grounding"])) - cited))
    else:
        changes.update(cited_outside_retrieval=None, retrieved_gold_unused=None)
    return changes


def advisory(runs):
    records = []
    for key, row in runs["raw2"].items():
        context = row["raw_retrieval"]
        if not context:
            continue
        ts = context["triage_signal"]
        gold = decision(row["reference_response"], "behavior")
        recommendation = STATUS_TO_BEHAVIOR[ts["recommended_status"]]
        other = runs["raw3"][key]
        a = decision(row["prediction"], "behavior") if usable(row) else None
        b = decision(other["prediction"], "behavior") if usable(other) else None
        paired = bool(a and b)
        records.append(dict(scenario_id=key, mandatory=ts["escalation_required"], gold=gold,
                            recommended=recommendation, without=a, with_advice=b, paired=paired,
                            changed=paired and a != b, beneficial=paired and a != gold == b,
                            harmful=paired and a == gold != b,
                            adopted_wrong=paired and a != recommendation == b and b != gold,
                            corrected_wrong=paired and recommendation != gold == b))
    summary = []
    for mandatory in (False, True):
        group = [r for r in records if r["mandatory"] == mandatory]
        valid = [r for r in group if r["paired"]]
        summary.append(dict(mandatory=mandatory, cases=len(group), paired=len(valid),
                            wrong_recommendations=sum(r["recommended"] != r["gold"] for r in valid),
                            **{k: sum(r[k] for r in valid) for k in
                               ("changed", "beneficial", "harmful", "adopted_wrong", "corrected_wrong")},
                            **{k + "_agreement": avg(r[k] == r["recommended"] for r in valid)
                               for k in ("without", "with_advice")}))
    return summary, records


def resources(row):
    m = row["metrics"]
    audit = row.get("ablation", {})
    post = row.get("postprocess_memory", {})
    inp, out = row.get("prompt_tokens"), row.get("generated_tokens")
    return dict(prompt_tokens=inp, generated_tokens=out,
                total_tokens=inp + out if inp is not None and out is not None else None,
                retrieval_s=row.get("retrieval_s"), generation_s=row.get("generation_s"),
                prediction_s=m["latency_s"], parsing_s=row["parsing_s"],
                initial_check_s=audit.get("initial_check_s"),
                fallback_generation_s=audit.get("fallback_generation_s"),
                fallback_recheck_s=audit.get("fallback_recheck_s"),
                postprocess_s=row.get("postprocess_s"),
                end_to_end_s=row.get("end_to_end_s", m["latency_s"] + row["parsing_s"]),
                process_rss_mib=m.get("process_peak_rss_mib"), post_rss_mib=post.get("process_peak_rss_mib"),
                cuda_mib=m.get("cuda_peak_allocated_mib"), ollama_resident_mib=m.get("ollama_model_resident_mib"),
                ollama_vram_mib=m.get("ollama_model_vram_mib"))


def resource_stats(items):
    stats = {}
    for field in items[0]:
        values = sorted(r[field] for r in items if r[field] is not None)
        stats[field + "_n"] = len(values)
        stats[field + "_mean"] = avg(values)
        if field.endswith("_mib"):
            stats[field + "_peak"] = max(values, default=None)
        if field.endswith("_tokens"):
            stats[field + "_sum"] = sum(values) if values else None
        if field in ("generation_s", "end_to_end_s"):
            stats[field + "_p50"] = median(values) if values else None
            stats[field + "_p95"] = values[math.ceil(.95 * len(values)) - 1] if values else None
    return stats


def semantic_review(runs, directory, ratings_path):
    """Blind reviewers to configuration and gold. Rate identical outputs once."""
    catalog = KGAdapter().grounding_facts
    queue, mapping = {}, []
    for arm, cases in runs.items():
        for key, row in cases.items():
            if not usable(row):
                continue
            response = row["prediction"]
            facts = {fid: catalog.get(fid, {}).get("source_text_span") for fid in response["grounding"]}
            content = dict(scenario_id=key, public_input=row["public_input"], answer=response, facts=facts)
            review_id = sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:20]
            queue[review_id] = dict(review_id=review_id, scenario_id=key,
                                    public_input=json.dumps(row["public_input"], ensure_ascii=False),
                                    answer=json.dumps(response, ensure_ascii=False),
                                    cited_text=json.dumps(facts, ensure_ascii=False),
                                    diagnosis_support="", action_support="", notes="")
            mapping.append(dict(arm=arm, scenario_id=key, review_id=review_id))
    ratings = {}
    dimensions = ("diagnosis_support", "action_support")
    if ratings_path:
        with ratings_path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                uid = row["review_id"]
                if uid not in queue or uid in ratings:
                    raise ValueError(f"Unknown or duplicate review ID {uid}")
                ratings[uid] = {d: row[d].strip().lower() for d in dimensions}
                if any(value and value not in LABELS for value in ratings[uid].values()):
                    raise ValueError(f"Unknown semantic rating at {uid}")
    template = directory / "semantic_review_template.csv"
    if ratings_path and template.resolve() == ratings_path.resolve():
        raise ValueError("Save reviewer labels in a separate file")
    if not template.exists():
        write_csv(template, [queue[k] for k in sorted(queue)])
    write_csv(directory / "semantic_review_key.csv", mapping)
    stats = []
    for arm in runs:
        for dimension in dimensions:
            labels = Counter(ratings.get(m["review_id"], {}).get(dimension, "")
                             for m in mapping if m["arm"] == arm)
            assessed = sum(labels[k] for k in LABELS - {"na", "unclear"})
            stats.append(dict(arm=arm, dimension=dimension, eligible=sum(labels.values()),
                              pending=labels[""], assessed=assessed, **{k: labels[k] for k in sorted(LABELS)},
                              supported_rate=ratio(labels["supported"], assessed)))
    write_csv(directory / "semantic_support.csv", stats)


def verifier_stats(runs):
    details = []
    for arm in ("C4", "C5"):
        for key, row in runs[arm].items():
            raw = runs["raw3"][key]
            audit = row["ablation"]
            recheck = audit.get("fallback", {})
            item = dict(arm=arm, scenario_id=key, decision=audit["decision"],
                        failures="|".join(audit["failures"]), verifier_pass=audit.get("full_verifier_passed"),
                        fallback_attempted=bool(recheck), fallback_failures="|".join(recheck.get("failures", [])),
                        independent_safety=recheck.get("independent_safety", {}).get("state"),
                        raw_score=raw["metrics"]["final_score"], final_score=row["metrics"]["final_score"])
            for name, field in (("behavior", "behavior_correctness"), ("top1", "differential_top1_precision")):
                item[name + "_before"] = bool(raw["metrics"][field]) if usable(raw) else False
                item[name + "_after"] = bool(row["metrics"][field]) if usable(row) else False
            details.append(item)
    report = []
    for arm in ("C4", "C5"):
        rows = [r for r in details if r["arm"] == arm]
        checked = [r for r in rows if r["verifier_pass"] is not None]
        replaced = [r for r in rows if r["decision"] == "kg_fallback"]
        for name in ("behavior", "top1"):
            before, after = name + "_before", name + "_after"
            report.append(dict(arm=arm, metric=name, checked=len(checked),
                passed_wrong=sum(r["verifier_pass"] and not r[before] for r in checked),
                passed_correct=sum(r["verifier_pass"] and r[before] for r in checked),
                failed_wrong=sum(not r["verifier_pass"] and not r[before] for r in checked),
                failed_correct=sum(not r["verifier_pass"] and r[before] for r in checked),
                fallback_attempted=sum(r["fallback_attempted"] for r in rows),
                fallback_released=len(replaced),
                fallback_fixed=sum(not r[before] and r[after] for r in replaced),
                fallback_broken=sum(r[before] and not r[after] for r in replaced),
                mean_score_change=avg(r["final_score"] - r["raw_score"] for r in rows),
                replaced_score_change=avg(r["final_score"] - r["raw_score"] for r in replaced)))
    return report, details


def analyze(root, *, c1=None, ratings=None):
    configs, runs = read_runs(root, c1)
    directory = root / "analysis"
    directory.mkdir(exist_ok=True)
    semantic_review(runs, directory, ratings)
    transitions = compare(runs)
    for name, pair in (("transitions", transitions), ("advisory", advisory(runs)),
                       ("verifier", verifier_stats(runs))):
        write_csv(directory / f"{name}.csv", pair[0])
        write_csv(directory / f"{name}_cases.csv", pair[1])
    performance, evidence_rows, evidence_summary, timings, timing_rows = [], [], [], [], []
    for arm, cases in runs.items():
        rows = list(cases.values())
        released = [r for r in rows if usable(r)]
        performance.append(dict(arm=arm, cases=len(rows), usable=len(released),
                                coverage=len(released)/len(rows),
                                score=avg(r["metrics"]["final_score"] for r in rows),
                                usable_score=avg(r["metrics"]["final_score"] for r in released),
                                **{field: avg(r["metrics"][field] for r in rows)
                                   for field in configs[arm]["scoring"]["weights"]}))
        values, measurements = [], []
        for key, row in cases.items():
            context = runs["raw3"][key]["raw_retrieval"]
            stats = evidence(row, context)
            values.append(stats)
            evidence_rows.append(dict(arm=arm, scenario_id=key, usable=usable(row), **stats,
                                      **evidence_changes(runs["C1"][key], row, context)))
            measurement = resources(row)
            measurements.append(measurement)
            timing_rows.append(dict(arm=arm, scenario_id=key, **measurement,
                                    prediction_error=row["resource_measurement"].get("memory_measurement_error"),
                                    post_error=row.get("postprocess_memory", {}).get("memory_measurement_error")))
        summary = {"arm": arm}
        for field in values[0]:
            summary[field] = avg(v[field] for v in values)
            summary[field + "_n"] = sum(v[field] is not None for v in values)
        evidence_summary.append(summary)
        timings.append(dict(arm=arm, **resource_stats(measurements)))
    for name, records in (("configuration_comparison", performance), ("evidence", evidence_summary),
                          ("evidence_cases", evidence_rows), ("resources", timings), ("resources_cases", timing_rows)):
        write_csv(directory / f"{name}.csv", records)

    lines = ["# Paired KG ablation results", "",
             f"Development cases per run — {len(runs['C1'])}. Retrieval {configs['C1']['retrieval_version']}.",
             f"Model — {configs['raw3']['arguments']['model']}. Dataset SHA-256 — {configs['C1']['dataset_sha256']}.", "",
             "| Stage | Usable | Score /100 | Behavior | Top-1 | Evidence F1 | Annotated confounder recall | Mean pipeline ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row, ev, timing in zip(performance, evidence_summary, timings):
        recall = ev["confounder_annotated"]
        display = f"{recall:.1%}" if recall is not None else "N/A"
        lines.append(f"| {row['arm']} | {row['usable']}/{row['cases']} | {row['score']:.2f} | "
                     f"{row['behavior_correctness']:.1%} | {row['differential_top1_precision']:.1%} | "
                     f"{row['evidence_agreement']:.1%} | {display} | {1000*timing['end_to_end_s_mean']:.1f} |")
    lines.extend(["", "## Decision changes", "",
                  "| Baseline | Stage | Metric | Fixed | Preserved | Broken | Unresolved | Withheld | Net correct |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for item in transitions[0]:
        lines.append("| {baseline} | {arm} | {metric} | {fixed} | {preserved} | {broken} | {unresolved} | ".format(**item)
                     + f"{item['withheld_correct'] + item['withheld_incorrect']} | {item['net_correct_change']:+d} |")
    lines.extend(["", "Net changes exclude pairs with no usable baseline. See transitions.csv for denominators.",
                  "Raw stages precede release checks. C3–C5 reuse one generation. Pipeline times sum measured stages.",
                  "Citation overlap and structural grounding do not establish semantic support. See semantic_support.csv for review coverage."])
    (directory / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--c1", type=Path, help="Override the C1 report folder")
    parser.add_argument("--ratings", type=Path, help="Completed copy of semantic_review_template.csv")
    options = parser.parse_args()
    print(analyze(options.root, c1=options.c1, ratings=options.ratings))
