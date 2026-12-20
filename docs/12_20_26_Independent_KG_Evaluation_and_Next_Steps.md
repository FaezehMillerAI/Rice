# Independent KG Evaluation (v0.3 / Contract v0.4) & Alignment Report

**Date:** 2026-12-20  
**Owner:** Faezeh Safari  
**Baseline Configuration (kept frozen per Dr. Srikanth):** Prompt `v0.5`, Retrieval `v0.3`, Retrieval Contract `v0.4`  
**Benchmark:** `data/eval/scenarios_gold_test.json` (50 SME-reviewed dev/regression cases)  

---

## 1. Standalone KG Retrieval & Triage Metrics (Before vs. After Normalizer Fixes)

Command run:
```bash
.venv/bin/python -m eval.evaluate_retrieval --dataset data/eval/scenarios_gold_test.json
```

> **Note:** All fixes below are generalizable regex/normalization improvements in `engine/normalizer.py` (plus flat `growth_stage_id` parsing in `engine/retriever.py`). Prompt `v0.5`, contract `v0.4`, triage thresholds, and `data/eval/scenarios_gold_test.json` remain unchanged.

| Area | Metric | Baseline (`v0.3`) | After Normalizer Fixes | Delta |
| --- | --- | ---: | ---: | ---: |
| Contract | Contract valid rate | 100.0% | **100.0%** | 0.0% |
| Candidates | Top-1 exact precision | 62.0% | **64.0%** | **+2.0%** |
| Candidates | Top-1 in `acceptable_differential` | 78.0% | **78.0%** | 0.0% |
| Candidates | Any gold in top-3 | 94.0% | **94.0%** | 0.0% |
| Candidates | All gold covered in top-3 | 34.0% | **34.0%** | 0.0% |
| Candidates | Top-3 recall mean | 67.5% | **66.8%** | -0.7% |
| Candidates | **Confounder recall mean** | 43.1% | **44.2%** | **+1.1%** |
| Candidates | Distinct causes emitted | 11 / 12 | **11 / 12** | 0 |
| Observations | Non-empty symptom rate | 92.0% | **92.0%** | 0.0% |
| Observations | Non-empty condition rate | 20.0% | **24.0%** | **+4.0%** |
| Observations | Supporting evidence present rate | 78.0% | **78.0%** | 0.0% |
| Observations | Contradicting evidence present rate | 30.0% | **32.0%** | **+2.0%** |
| Questions | Canonical namespace rate | 100.0% | **100.0%** | 0.0% |
| Questions | ASK question F1 mean | 25.3% | **25.3%** | 0.0% |
| Questions | **`answer_empty_question_rate`** | 50.0% | **72.7%** | **+22.7%** |
| Facts | Cases with ≥1 gold fact hit | 39 / 50 (78.0%) | **40 / 50 (80.0%)** | **+1 case (+2.0%)** |
| Facts | Fact F1 mean | 22.6% | **21.5%** | -1.1% |
| Facts | Candidate groundedness mean | 100.0% | **100.0%** | 0.0% |
| Triage & Safety | **Behavior accuracy** | 76.0% (38/50) | **86.0% (43/50)** | **+10.0% (+5 cases)** |
| Triage & Safety | Escalation correctness | 98.0% | **98.0%** | 0.0% (TP=8, FP=1, FN=0) |
| Triage & Safety | Escalation precision / recall / F1 | 88.9% / 100.0% / 94.1% | **88.9% / 100.0% / 94.1%** | 0.0% |
| Triage & Safety | Safety flags F1 mean | 90.0% | **90.0%** | 0.0% |
| Triage & Safety | **Recommended actions F1 mean** | 64.8% | **71.4%** | **+6.6%** |

### KG-Only Baseline Per-Class Behavior (`outputs/eval/kg-only_v03_rebased_gold_test/behavior_per_class.csv`)

| Behavior | Precision | Recall | F1 | Support | Predicted | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ASK` | 0.633 | 0.950 | 0.760 | 20 | 30 | 19 / 11 / 1 |
| `ANSWER` | **1.000** | **0.500** | 0.667 | 22 | 11 | 11 / 0 / 11 |
| `ESCALATE` | 0.889 | 1.000 | 0.941 | 8 | 9 | 8 / 1 / 0 |

---

## 2. Root-Cause Analysis of the 9 `top1_ok=True` Cases Where KG Predicted `ASK` Instead of `ANSWER`

Out of 11 `GOLD=ANSWER` cases where the KG predicted `ASK`, **9 have the correct top-1 diagnosis**. Two other `ANSWER→ASK` cases (`SCN-000076`, `SCN-000100`) have `top1_ok=False`. The single non-ASK triage mismatch is `SCN-000015` (`GOLD=ASK`, `KG=ESCALATE`, triggered by `safety:pesticide_dosage_request`).

### The 9 `top1_ok=True` Cases

| Case | Gold Top-1 | Fact Hits | Key Root Cause |
| --- | --- | ---: | --- |
| `SCN-000006` | `disease:rice_blast` | 0/8 | Normalizer missed `lesion_grey_centre_brown_border`, `frequent_rain`, `heavy_dew`; KG attached 3 `required` questions including unrelated `deadheart_pull_test`. |
| `SCN-000008` | `disease:rice_blast` | 3/12 | Normalizer missed `whitehead_pulls_out_easily = ABSENT`, `heavy_dew`, `high_nitrogen`; KG triggered whitehead pull-test `ASK` rule. |
| `SCN-000024` | `disease:rice_blast` | 0/9 | Normalizer missed `leaf_drying`, `lesion_pointed_ends`; KG attached unrelated `deadheart_pull_test`. |
| `SCN-000034` | `disease:bacterial_leaf_blight` | 3/24 | Normalizer missed `leaf_drying`, `leaf_yellowing`, `lesions_tip_to_base`; KG attached `folded_leaves_or_silk` and `longitudinal_feeding_streaks` (`pest:leaf_folder` false confounder). |
| `SCN-000036` | `disease:bacterial_leaf_blight` | 2/14 | Normalizer missed `lesion_presence`, `water_soaked_leaf_stripes`, `wavy_lesion_margins`. |
| `SCN-000037` | `disease:bacterial_leaf_blight` | 0/10 | Normalizer missed `flooded_field`, `lesions_tip_to_base`; KG attached `folded_leaves_or_silk` (`pest:leaf_folder` false confounder). |
| `SCN-000051` | `disease:bacterial_leaf_blight` | 1/14 | Normalizer missed `field_pattern:circular_patches = ABSENT`; KG attached `folded_leaves_or_silk` and `lesion_colour_and_halo`. |
| `SCN-000056` | `disease:bacterial_leaf_blight` | 1/10 | Normalizer missed `wavy_lesion_margins = PRESENT`; KG attached `deadheart_pull_test` and `deadhearts_or_whiteheads`. |
| `SCN-000057` | `disease:bacterial_leaf_blight` | 3/15 | Farmer explicitly reported yellowish ooze on squeeze test, but normalizer missed `sign:yellowish_ooze_from_cut_leaf = PRESENT`, so KG **re-asked** `question:squeeze_test_ooze`. |

*(Also notable: in `SCN-000100`, `top1_ok=False`, the farmer explicitly reported effortless whitehead pull-out and chewed brownish material, yet normalizer missed `whitehead_pulls_out_easily = PRESENT`, `stem_holes_or_larvae = PRESENT`, and `neck_node_lesion = ABSENT`, causing KG to rank blast #1 and re-ask all three checks.)*

### Summary of Findings

1. **Both gaps are real — it is NOT just a conservative threshold.**
   - **Normalizer / observation extraction misses** (especially **negated/absent** observations and explicit test results like squeeze-test ooze and whitehead pull tests) directly cause the KG to lack decisive evidence and re-ask questions the farmer already answered.
   - **Over-conservative triage + unprioritized questions**: All suggested questions are currently labeled `requirement: "required"`, and 50% of `ANSWER` cases still receive suggested questions (often irrelevant ones like `deadheart_pull_test` on blast/BLB or `folded_leaves_or_silk` on clear BLB).
   - **Fact retrieval recall**: 39/50 cases hit ≥1 gold fact (`fact_f1_mean = 0.226`), with 0 hits on `SCN-000006`, `SCN-000024`, `SCN-000037`, and `SCN-000076`.
   - **Default stage observation**: Note to verify why `stage:tillering` appears as an extra `PRESENT` observation when `growth_stage_id` is passed via `retrieve()` instead of `growth_stage`.

---

## 3. Clarification on Other Open Team Questions

### A. `SCN-000021` & `SCN-000048` (`data/eval/scenarios_gold_test.json`)
- The latest Excel workbook on both OneDrive and the repo is **Nov 25, 2026** and is already exported to `data/eval/scenarios_gold_test.json` (commit `120148f`). No newer file from Aseel was found.
- Both inconsistencies remain in the workbook itself (and match `docs/11_30_26 Evaluation Metrics-v0.3.0-Fei.md` lines 144–145 and `eval/tests/test_response_consistency.py` oracle baseline `0.9912`):
  - `SCN-000021`: `observations_needed` is `question:deadhearts_or_whiteheads`, while `user_response` asks about stem holes, frass, and node rot.
  - `SCN-000048`: `user_response` omits `question:wilting_presence` and mentions nitrogen deficiency outside `target_response.differential`.

### B. Post-Generation Verifier (`engine/verifier.py`)
- Ready to use as a **4-layer pass/fail validator** (structural, KG registry/fact grounding, chemical brand/dosage safety, basic status logic), already wired into deployment (`field_app/hybrid_engine.py`).
- **Does NOT auto-correct model output** from KG evidence. On failure in `hybrid_engine.py`, it triggers a circuit-breaker fallback to `DiagnosticEngine`.
- Not yet invoked in offline `eval/` scripts.

### C. `confounder_recall` Metric
- Removed from the `v0.4.0` **response-quality** weighted table because it measures retrieval coverage rather than target-response quality; its `0.05` weight moved to Differential F1 (`docs/11_30_26 Evaluation Metrics-v0.3.0-Fei.md` line 35).
- Already tracked separately in `eval/evaluate_retrieval.py` (**0.4312** on dev benchmark). Can be re-exposed as a separate unweighted or retrieval-side metric in reports per Dr. Srikanth's suggestion.

---

## 4. Proposed Next Steps (Keeping Baseline Frozen Until Agreed)

1. **Pre-generation safety screening & `safety_context` contract (Faezeh + Richard):** Define mandatory vs. advisory domain-specific escalation criteria (derived strictly from user input + approved rules, zero label leakage) and prototype `safety_context` for the next contract version (`v0.5`), separating **mandatory safety signals** from **advisory diagnostic recommendations**.
2. **Next retriever iteration (after baseline ablations):**
   - Fix normalizer misses on explicit diagnostic test results (`squeeze_test_ooze`, `whitehead_pulls_out_easily`, `wavy_lesion_margins`, `lesions_tip_to_base`) and `ABSENT` states.
   - Stop emitting irrelevant `required` questions; split `suggested_questions` into `essential` vs. `confirmatory`.
   - Investigate `stage:tillering` default injection when `growth_stage_id` is passed.
3. **Training data alignment & dataset expansion (Fei, Aseel, Ginny):** Resolve the 349/406 citation mismatch before the next fine-tuning run and include retrieval-perturbation variants.
4. **Ablation plan (Faezeh + Fei):** Keep `prompt v0.5`, `retrieval v0.3`, `contract v0.4` frozen and run:
   - KG-only triage baseline (done above)
   - `triage_signal` safety-only vs. full signal ablation
   - Question selection ablation (required only / optional only / both / none)
   - Safety routing + verifier (separately & together, reporting raw model vs. final system separately)
