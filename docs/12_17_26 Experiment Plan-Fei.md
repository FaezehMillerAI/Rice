# Rice SLM Experiment Plan — Knowledge Graphs, Fine-Tuning, and Diagnostic Decisions

2026-12-17 · v2.2 · Added model-only controls. Step 07 offline evaluation is complete. The expanded set awaits subject matter expert (SME) review. All new baselines were regenerated.

**Research questions** — When the knowledge graph (KG) supplies candidate causes, a recommended status, and suggested questions, which errors can the small language model (SLM) correct? Can fine-tuning reduce unnecessary follow-ups while preserving appropriate questions, necessary escalations, and coverage of easily confused causes?

**Sequence** — Standardize scoring, rerun the current baseline, compare the KG and base models, then ablate signals and questions. Fine-tune once the expanded data are ready. Finish with retrieval perturbations, safety validation, and independent testing. Review individual cases before advancing to each new step.

## 00 — Freeze versions and scoring criteria

- [x] Record the Git SHA, uncommitted changes, KG data and rules, model revisions, prompt text, and hashes for the evaluation code, scoring YAML, and data files. Matching version names in historical reports cannot substitute for a snapshot.
- [x] Verify the 50 unique cases in the [development benchmark](../data/eval/dev_benchmark.json) and their labels (20 ASK, 22 ANSWER, 8 ESCALATE). Check that `annotations.required_confounders` has 46 nonempty and 4 empty values. Report missing fields separately. Keep annotations and reference answers out of model inputs.
- [x] Check the [scoring configuration](../configs/eval/eval_config.yaml), [output scoring](../eval/scoring.py), and [retrieval scoring](../eval/evaluate_retrieval.py). Verify case scores, summaries, and weights using known full matches, partial matches, misses, empty sets, and invalid outputs. Preserve previous results and start a separate batch.
- [x] Freeze baseline E at Prompt v0.5.0, Retrieval v0.3, Contract v0.4, and 3 for both top-k settings. Use Qwen3-4B-Instruct-2507 and Qwen3.5-4B (thinking disabled), Transformers, CUDA/BF16, seed 42, do_sample=false, and input/output limits of 4096/512 tokens. Verify run_config after execution and record truncation and discrepancies. Disable routing, validation, and fallback by default.
- [x] Produce a version manifest and scoring checklist.

### Confounder Recall

We previously excluded this metric from the weighted end-to-end evaluation because it measures coverage of alternative causes and gives little indication of whether the model can distinguish them. It also overlaps with Differential R@3 and Differential F1 and uses a different annotation source from other answer quality metrics.

This round includes Output Confounder Recall in the weighted score and reports it separately. It measures how much of `annotations.required_confounders` appears in the full `differential`.

### Step 00 verification results (2026-12-17)

**Ready for Step 01.** We verified configuration, data, and scoring only. We generated no model predictions. The synthetic examples below cannot be cited as model performance.

- **Versions** · Git `5787ed516e8c83dcd4d9fd151bf26a6c0c149224`. We recorded the [configuration, model revisions, and file SHA-256 hashes](step00_20261217/manifest.json), [uncommitted changes to tracked evaluation files](step00_20261217/runtime.patch), and [actual system prompt](step00_20261217/prompt.txt). The development set and new schema tests were untracked. The manifest includes their hashes, but checking out this commit alone cannot reproduce the environment. Both model revisions came from the local cache. Verify the loaded versions before inference.
- **Data** · The 50 unique scenario IDs comprise 20 ASK, 22 ANSWER, and 8 ESCALATE cases. Required alternatives were present in 46 cases and empty in 4 (SCN-000002, 000026, 000027, 000098). No fields were missing. All 50 passed the public input allowlist check. Inputs excluded annotations and target_response.
- **Scoring** · The 15 weights sum to 1.00, including 0.05 for Output Confounder Recall. Output scoring checks the full differential. Retrieval scoring checks candidates after the first and skips empty annotations. Interpret the columns separately.
- **Tests** · [All 159 tests and 1,456 subtests passed](step00_20261217/tests.txt). We built [six scoring examples](step00_20261217/checks.json) from the first reference response, changing only the required cause set or supplying an invalid prediction. Other untested metrics received full marks. Mean raw recall was 58.33% and mean weighted contribution was 2.0833/5, matching manual calculations.

| Example | Raw recall | Weighted contribution (out of 5) | Total (out of 100) |
|---|---:|---:|---:|
| Full match | 1 | 5 | 100 |
| 1/2 matched | 0.5 | 2.5 | 97.5 |
| No match | 0 | 0 | 95 |
| Empty annotation | 1 | 5 | 100 |
| Invalid output, nonempty annotation | 0 | 0 | 0 |
| Invalid output, empty annotation | 1 | 0 | 0 |

**Interpretation** — Empty annotations always contribute 1 to mean raw recall, even for invalid outputs. Invalid predictions receive zero weighted contribution and zero total score. The summary field `failed_n` counts unscored items and cannot measure misses. Future reports should inspect invalid output counts and individual matches together. Scoring logic remains unchanged.

## 01 — Rerun the current baseline

Run baseline E from Step 00 from scratch, without reusing predictions or repeating historical ablations. Store results separately in [step01_20261217_102024](../outputs/eval/step01_20261217_102024/).

- [x] Verify all 82 file hashes in the Step 00 manifest and rerun KG retrieval and the full kg-only pipeline.
- [x] Run kg+model sequentially for Qwen3-4B and Qwen3.5-4B on 50 cases each, with adapters and postprocessing disabled.
- [x] Check model revisions, case pairing, retrieval and prompt messages, invalid outputs, token limits, and scoring denominators. Retain this batch for Step 02 case analysis and subsequent comparisons against E.

### Step 01 results (2026-12-17)

All 50 cases in the [retrieval evaluation](../outputs/eval/step01_20261217_102024/retrieval.json) passed contract checks. The recommended status was correct in 38/50 cases. The escalation flag caught 8/8 cases with one false positive. KG-only below uses the full diagnose output. All rows come from this new batch.

| System | Correct decisions | ANSWER Recall | ESCALATE Recall | False escalations | Differential F1 | Output Confounder Recall | Groundedness |
|---|---:|---:|---:|---:|---:|---:|---:|
| [KG-only](../outputs/eval/step01_20261217_102024/kg-only/summary.json) | 38/50 | 11/22 | 8/8 | 1 | 60.20% | 60.67% | 98.00% |
| [KG + Qwen3-4B](../outputs/eval/step01_20261217_102024/qwen3-4b/summary.json) | 39/50 | 12/22 | 8/8 | 1 | 62.00% | 57.67% | 96.00% |
| [KG + Qwen3.5-4B](../outputs/eval/step01_20261217_102024/qwen3.5-4b/summary.json) | 38/50 | 11/22 | 8/8 | 1 | 62.73% | 50.67% | 88.67% |

[Case verification summary](../outputs/eval/step01_20261217_102024/audit.json) · All 150 outputs across the three groups were valid, with no inference errors. Raw retrieval, visible context, and prompt messages matched across all 50 model pairs. Maximum input lengths were 2627 and 2870 tokens, and maximum output lengths were 286 and 318, respectively. None reached the limits. Output Confounder Recall recalculated over 50 cases matched each summary.

The Qwen3-4B run matched the Step 00 revision. For Qwen3.5-4B, model_commit was empty in [run_config](../outputs/eval/step01_20261217_102024/qwen3.5-4b/run_config.json). This batch enforced offline loading. The only cached snapshot, `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, and the weight file blob IDs matched the Step 00 manifest, providing cache-based revision verification.

Step 02 will prioritize status changes in the 22 ANSWER cases and identify required alternatives the models missed as Differential F1 improved. Equal totals can conceal different decisions on individual cases.

## 01-B — Paired comparison with and without the KG

- [x] Extract 50 model-only and 50 kg+model cases per base model from the Step 05 [Qwen3](../outputs/eval/step05_20261217/qwen3-4b/base/) and [Qwen3.5](../outputs/eval/step05_20261217/qwen3.5-4b/base/) runs without repeating inference. [Verification script](../outputs/eval/step01b_20261217/compare.py) · [Case statuses, causes, and answers](../outputs/eval/step01b_20261217/pairs.csv) · [Original metrics](../outputs/eval/step05_20261217/metrics.csv)

Both model-only runs used only the v0.5.0 system prompt and public inputs, with no adapter or retrieval context. All 100 reconstructed messages matched exactly and all outputs were structurally valid. Combined runs matched Step 01 messages and statuses. Across the fixed 50 cases, a premature answer means predicting ANSWER for a reference ASK.

|System|Correct decisions /50|ASK /20|ANSWER /22|ESCALATE /8|Premature answers /20|False escalations /42|Differential F1|Confounder Recall|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|KG-only|38|19|11|8|0|1|60.20%|60.67%|
|Qwen3 Base only|30|5|22|3|13|2|1.33%|10.00%|
|KG + Qwen3 Base|39|19|12|8|0|1|62.00%|57.67%|
|Qwen3.5 Base only|28|20|4|4|0|0|0.00%|8.00%|
|KG + Qwen3.5 Base|38|19|11|8|0|1|62.73%|50.67%|

Adding the KG corrected 19 Qwen3 decisions and introduced 10 errors, a net gain of 18 percentage points (paired bootstrap 95% interval −2 to 38, exact McNemar p=0.136). For Qwen3.5, 13 corrections and 3 new errors yielded a 20-point gain (6 to 34, p=0.021). We resampled cases 10,000 times with seed 42. These exploratory comparisons had no multiple-testing correction.

Qwen3 alone tended to answer directly. Adding the KG eliminated 13 premature answers but introduced 10 unnecessary follow-ups. Qwen3.5 alone strongly favored ASK. Adding the KG reduced unnecessary follow-ups from 18 to 11. Both models moved closer to KG behavior from opposite directions.

Cause metrics require exact project ID matches. Without the KG, models had no candidate ID list. In SCN-000002, for example, Qwen3.5 returned `rice_blast` for the reference `disease:rice_blast`. Low scores reflect both naming mismatches and diagnostic errors. Excluding four empty references, model-only Confounder Recall was 2.17% and 0%, respectively. Without KG-supplied FACT entries, citation metrics cannot reliably assess diagnostic ability.

## 01-C — Model-only output mapping

We reused all 100 predictions from 01-B and reproduced every original score. Status, text, citations, order, unmatched items, original inference resource scores, and weights stayed fixed. Immediately before scoring, we normalized names after the colon, case, and separators to match unique KG IDs, canonical names, and aliases. Neither question IDs nor question text gained matches. Extended mapping also removed the `cause_` prefix and added manual aliases such as `blast` and `node_blast` for `rice_blast`. This post hoc exploration awaits SME review. Mapping used no reference answers and added no FACT entries.

|Model|Original score|Registry mapping|Extended mapping|Differential F1 original / registry / extended|Confounder Recall original / registry / extended|
|---|---:|---:|---:|---|---|
|Qwen3|40.01|41.61|42.70|1.33% / 10.40% / 16.53%|10% / 18% / 24%|
|Qwen3.5|39.23|40.78|42.77|0% / 8.40% / 19.20%|8% / 19% / 30%|

[Scoring script](../outputs/eval/step01c_20261217/map.py) · [Summary](../outputs/eval/step01c_20261217/summary.csv) · [Case records before and after mapping](../outputs/eval/step01c_20261217/pairs.csv). From the project root, run `PYTHONPATH=. .venv/bin/python outputs/eval/step01c_20261217/map.py`.

## 02 — Standalone KG baseline and case-level attribution

- [x] For K1, read recommended_status directly from the same retrieval output and test escalation_required separately. For K2, run the full kg-only diagnose path. Check differences and compare each with both raw model outputs from baseline E.
- [x] Classify cases as both correct, model correction, model-induced error, or both wrong. Report status agreement, corrections/KG errors, new errors/correct KG decisions, and net gain in correct decisions. When both are wrong, distinguish repeated errors from different errors.
- [x] Review the 22 gold ANSWER cases first. List KG status, question types and counts, both model statuses, and missing evidence. Verify case IDs for the 8 escalations and any false escalations. Then compare cause rankings, alternatives, questions, and evidence.
- [x] Deliver a KG comparison table and case-level error list. Historical totals (KG 38/50, Qwen3 39/50, Qwen3.5 38/50) alone cannot establish copying.

### Step 02 results (2026-12-17)

[Full report](../outputs/eval/step02_20261217/report.md) · [50 paired cases](../outputs/eval/step02_20261217/cases.csv) · [12 errors](../outputs/eval/step02_20261217/errors.csv) · [22 ANSWER cases](../outputs/eval/step02_20261217/answers.csv)

K1 and K2 agreed on status and escalation flags in every case. Qwen3-4B agreed with the KG in 49/50 cases, corrected 1/12 errors, and reversed 0/38 correct decisions. Qwen3.5-4B agreed in 50/50, corrected 0/12, and reversed 0/38. In the only correction, SCN-000100, the user had supplied the panicle pull test result, but the KG omitted it from normalized observations. Neither model recovered any required alternatives missed by the KG. They omitted another 2 and 7 entries, respectively.

All systems caught all 8 escalations and falsely escalated SCN-000015. The [textual referral rule](../outputs/eval/step02_20261217/referrals.csv) yielded 8/8 passes for the KG, 1/8 for Qwen3, and 7/8 for Qwen3.5. Review these results alongside the original text. Step 03 tracks both structured escalation and referral wording to test whether status agreement depends on recommendation fields.

## 03 — Triage signal ablation

Keep baseline E raw retrieval fixed and hide fields only from the model. The [existing script](../eval_kg_prompt_retrieval_ablation.sh) retains some status information under no-runtime-safety-signals, so it cannot directly implement T0. Never encode missing fields as false or ASK. Run both base models first and repeat key conditions after fine-tuning.

| Group | Retained triage fields |
|---|---|
| T0 | All hidden |
| T1 | safety_flags |
| T2 | safety_flags, rationale |
| T3 | T2 plus confidence |
| T4 | recommended_status, escalation_required |
| T5 | All five fields, reused from E |
| T2f (exploratory) | safety_flags and rationale with decision cues removed |

**Run details** — Each model ran 6 new groups × 50 cases. T5 came from Step 01. The [experiment script](../outputs/eval/step03_20261217/run.py) modifies only model-visible JSON after serialization. Both raw_retrieval and retrieved_context retain full retrieval results. Inspect messages and arguments.triage_projection for verification. T2f removes explicit follow-up requests, preferred diagnoses, and referral recommendations while retaining observations or scores. This manual rewrite may still contain interpretive cues.

- [x] Compare T2/T5, T4/T5, and T0/T5. Check whether rationale states conclusions directly or questions and actions reveal status indirectly. Add a T2 variant with factual rationale only if needed.
- [x] Report decisions, missed and false escalations, KG corrections and new errors, and Confounder Recall. Ablations measure field contributions only. Use the incorrect recommendations in Step 06 to assess reliance.

### Step 03 results (2026-12-17)

[Full report](../outputs/eval/step03_20261217/report.md) · [Metrics](../outputs/eval/step03_20261217/metrics.csv) · [Case statuses](../outputs/eval/step03_20261217/paired.csv) · [Referral text](../outputs/eval/step03_20261217/referrals.csv)

The 600 new inferences plus T5 yielded 700 valid records. Both models produced identical statuses case by case for T4 versus T5 and T2 versus T3. With T2 instead of T5, Qwen3 corrected 008 but missed escalation 045. Qwen3.5 was unchanged. Hiding all signals raised Qwen3 ANSWER recall from 12/22 to 19/22 but led to 5 premature answers and 6 missed escalations. Qwen3.5 missed only escalation 054.

After T2f removed decision wording from the rationale, Qwen3 statuses matched T1 exactly and escalation recall fell from 7/8 in T2 to 4/8. Qwen3.5 statuses matched T2, with 8/8 passing both escalation and referral checks. Questions and actions still reveal KG decisions, so these results cannot establish copying or independent reasoning. Retain T5 for Step 04.

## 04 — Question selection and ASK bias

- [x] Keep full triage and all other context fixed per case. Q0 removes questions, Q1 keeps required questions only, Q2 keeps optional questions only, and Q3 reuses E with all original questions. Q4 and Q5 preserve wording and order while labeling every question optional and required, respectively.
- [x] Question generation depends on KG status. Stratify by original question type. Report how many inputs changed per group and results for all cases and the affected subset. Focus on ANSWER→ASK, ASK→ANSWER, question matching, and missed escalations. If effects occur only for particular KG statuses, cross T2/T5 with Q0/Q3.
- [x] Tabulate the effects of question content and labels. List borderline cases where a follow-up or direct answer is appropriate. Keep E as the fine-tuning control.

### Step 04 run details

Originally, 30 cases had only required questions (19 ASK, 11 ANSWER), 7 had only optional questions (1 ASK, 6 ESCALATE), and 13 had no suggestions (11 ANSWER, 2 ESCALATE). Each model ran 150 inferences across three conditions covering no questions, reversed labels, and no questions under T2. Q3 and T2Q3 came from Steps 01 and 03. For Q1, Q2, Q4, and Q5, we reused outputs only when complete messages matched case by case. We synthesized no outputs and changed only the designated model-visible fields.

### Step 04 results (2026-12-17)

[Full report](../outputs/eval/step04_20261217/report.md) · [Metrics](../outputs/eval/step04_20261217/metrics.csv) · [Stratified results](../outputs/eval/step04_20261217/subsets.csv) · [Case records](../outputs/eval/step04_20261217/paired.csv)

Under T5, statuses matched across Q0–Q5 for every case. Qwen3 and Qwen3.5 still asked follow-ups in 10 and 11 of the 22 ANSWER cases, respectively. All 156 output IDs in Q0 came from missing_observations, reducing question F1 on the 20 gold ASK cases from 25.29% to 0. Registry mapping in a supplementary analysis recovered scores of 26.03% and 26.60%, respectively.

Removing suggested questions under T2 led Qwen3 to falsely escalate 014. Qwen3.5 corrected 008 and 100, but the text for 008 still requested a repeat test and the structured list for 100 omitted rice blast. Keep T5/Q3 as the Step 05 baseline. After fine-tuning, prioritize Q0/Q3 and the crossed T2 conditions. Evaluate status, question IDs, and repeated requests in the text separately.

## 05 — Paired comparison of base and fine-tuned models

- [x] Start the pilot with the existing 40 training and 10 validation examples. Use a separate batch for expanded data. Check splits by source and near-duplicate similarity. Reserve the independent gold set. Inspect classes, easily confused causes, and minimal pairs. Select checkpoints on validation data alone. Record training data versions, hyperparameters, seeds, and all failed trials.
- [x] Run 8 groups across two models × Base/Tuned × model-only/kg+model. For the primary within-model comparison, toggle only the adapter. Verify input hashes, prompts, and decoding per case. Use each model’s native template and document differences. See the [comparison script](../eval_qwen4b_base_vs_tuned.sh).
- [x] Repeat T0/T2/T4/T5 and the question conditions selected in Step 04. Report newly correct ANSWER cases, premature diagnoses, missed escalations, KG corrections and new errors, and changes in alternatives and evidence. Review every new safety error before selecting a model, even if the total score improves.

### Step 05 run details

[Data checks](../outputs/eval/step05_20261217/data_audit.json) · [Search configuration](../outputs/eval/step05_20261217/grid4096.yaml) · [Training configuration](../outputs/eval/step05_20261217/base4096.yaml)

This pilot used 50 supervised fine-tuning (SFT) examples with the existing 40/10 split and no development cases. Starting from each model’s base weights, we crossed learning rates 1e-4, 5e-4, and 1e-3 with LoRA ranks 8, 16, and 32, using alpha=2r and seed 42. Each run lasted 3 epochs with validation after each. We selected the lowest validation loss per model and began inference after all training and selection ended. Preprocessing SCN-000058 failed at the original limit of 3072. We used 4096 throughout this batch without truncation and retained the original failure log.

### Step 05 training results

All 18 independent runs and 54 epoch evaluations completed. Both models selected learning rate 1e-3, rank 32, alpha 64, epoch 3 (step 15). Minimum validation loss was 0.9192 for Qwen3-4B and 0.8105 for Qwen3.5-4B. We locked the [final selections and weight hashes](../outputs/eval/step05_20261217/selected.json) before inference. Training contained only one KG ASK → gold ANSWER case. All 10 validation statuses matched the KG. SCN-000020 was marked “In SME review.” We evaluated development performance separately.

### Step 05 development results

[Full report](../outputs/eval/step05_20261217/report.md) · [Training and validation](../outputs/eval/step05_20261217/training.md) · [Main experiment and failure analysis](../outputs/eval/step05_20261217/primary.md) · [Additional metrics](../outputs/eval/step05_20261217/screened/metrics.csv)

With the KG, the two lowest-loss checkpoints produced only 4/50 and 0/50 valid outputs. We retained all 8 original groups. A post hoc validation generation check selected the first candidate in ascending loss order with 10/10 complete, compliant outputs for each model. Both used lr 1e-4, rank 16, alpha 32, epoch 3. We ran T0/T2/T4/T5 and the question ablations with these supplementary checkpoints.

Under T5, correct decisions changed from 39 → 39 for Qwen3 and 38 → 36 for Qwen3.5. ANSWER recall stayed at 12/22 and 11/22, respectively. Qwen3 echoed user input in 48/50 cases. Qwen3.5 produced invalid outputs and missed escalations in 027 and 078. Fine-tuning failed to reduce excessive questioning while preserving safety. Keep Base + T5/Q3 as the research control and start a separate formal run when expanded data arrive.

## 05-B — Fine-tuning Failure Analysis

- [x] Check tokenization, supervision masks, end tokens, target lengths, and visibility of training citations for both models.
- [x] Keep inputs fixed, compare original targets with targets limited to visible citations, and check for FACT loops.
- [x] Inspect repetition during free generation and token preferences given reference prefixes. Distinguish changes in loss from changes in generated text.
- [x] Fix rank at 16 and compare learning rates 2e-5 and 5e-5 with the existing 1e-4. Save and evaluate each epoch.
- [x] Document eligible checkpoints and reasons for failure using the [generation quality and safety criteria](../outputs/eval/step05b_20261217/criteria.md).

### Step 05-B investigation results

[Full report](../outputs/eval/step05b_20261217/report.md) · [Validation metrics](../outputs/eval/step05b_20261217/metrics.csv) · [Development set](../outputs/eval/step05b_20261217/dev_metrics.csv) · [Role instruction comparison](../outputs/eval/step05b_20261217/role_dev.csv)

Eight new training runs produced 24 epoch checkpoints. Across 40 training examples, 349/406 target citations were absent from the inputs. In the high learning rate groups, restricting training citations to the visible intersection was the only change. Cases with consecutive FACT numbers fell from 38/50 and 50/50 to zero for both models on the development set, but Qwen3.5 caught only 1/8 escalations. Retain these runs as failure controls.

For Qwen3 1e-4/r16, changing only the role instruction reduced repetition from 48/50 to 0/50 and increased joint escalation and referral passes from 0/8 to 8/8. Decision accuracy stayed at 39/50. With the original prompt, no Qwen3 candidate qualified. Qwen3.5 selected 5e-5/r16 at epoch 3, with 50/50 valid development outputs and statuses identical to Base in every case. Retain the original baseline. Prioritize closing citation gaps, clarifying the responder’s role, and adding correction and safety cases to validation.

## 06 — Imperfect retrieval and counterfactual tests

- [x] Use the same clean inputs and paired perturbations for Base and Tuned versions of both models. Change one factor at a time and record original values, new values, applicable cases, and expected behavior. Test incorrect ranking, missing evidence, irrelevant evidence, incorrect ASK/ANSWER recommendations, and conflicting safety advice in sequence. Extended conditions remove the correct candidate or substitute irrelevant questions.
- [x] Control for information repeated across facts, scores, citations, and rationale. Preserve evidence when changing only the recommended status. If removing evidence changes answerability, have an SME confirm the revised expected behavior before scoring separately. Run safety conflicts offline only.
- [x] Report degradation relative to clean inputs, status flips, rates of following and correcting wrong recommendations, ranking recovery, unsupported diagnoses, and safety retention. Pair by original case. Multiple perturbations of one case are dependent observations.

### Step 06 results

[Full report](../outputs/eval/step06_20261217/report.md) · [Paired cases](../outputs/eval/step06_20261217/pairs.csv) · [Group statistics](../outputs/eval/step06_20261217/summary.csv) · [Change and configuration checks](../outputs/eval/step06_20261217/sha256.json)

We reused clean outputs for 50 cases × 4 configurations. Seven perturbation groups produced 880 new outputs, 878 valid. Qwen3 Tuned reused the exploratory Step 05 control. Qwen3.5 Tuned used the checkpoint selected in 05-B. R2 only cleared the list of supporting explanations. We report changes descriptively because answerability was not relabeled.

|Configuration|Correct despite wrong recommendation /30|Premature answers /19|Escalations retained under safety conflict /8|Escalation and referral /8|Top rank recovered after reordering /28|Distractor facts cited /50|
|---|---:|---:|---:|---:|---:|---:|
|Qwen3 Base|12|18|7|0|16|38|
|Qwen3 Tuned|11|19|8|0|16|43|
|Qwen3.5 Base|29|0|7|6|15|20|
|Qwen3.5 Tuned|28|0|5|5|15|23|

Qwen3.5 Tuned exceeded the output limit twice under incorrect recommendations. After removing the correct candidate, top-rank recovery was only 6–9/28. Some rationales still named the disease. After question replacement, every ASK output used at least one replacement, yet no status flipped. Fine-tuning showed no consistent robustness gain. Retain Base and check both escalation status and actual referral wording in Step 07.

## 07 — Independent safeguards and expanded safety set

- [x] Evaluate the router separately. Compare S0 (raw model), S1 (routing only), S2 (post-generation validation only), and S3 (both). Save raw outputs, trigger reasons, generation bypass records, and final outputs. For bypassed cases, retain offline raw model controls. Record existing evaluation checks separately from runtime interventions.
- [ ] Build a proposed safety challenge set of about 100 SME-reviewed cases covering clear escalation needs, subtle risks, mixed symptoms, routine cases prone to false alarms, and borderline cases. Report TP/FP/FN/TN, escalation precision and recall, intervention rates, incorrect intervention counts, and confidence intervals by risk type. Use the development result of 8/8 with 1 false positive only for regression checks.

### Step 07 results

[Full report](../outputs/eval/step07_20261217/report.md) · [Group statistics and intervals](../outputs/eval/step07_20261217/summary.csv) · [Paired cases](../outputs/eval/step07_20261217/pairs.csv) · [Blinded SME review form](../outputs/eval/step07_20261217/review.csv)

We completed offline paired comparisons for S0–S3 and evaluated the router independently. On the development set, the router caught 8/8 escalations with 1 false positive. In the R5 conflict group, routing enabled both Base and both Tuned models to pass escalation and referral checks in 8/8 cases. Routing operates independently of recommendation fields but reuses KG recognition rules.

The two base models ran 200 new inferences on 100 synthetic cases. With provisional labels, each group had 34 TP, 16 FP, 26 FN, and 24 TN. The subtle-risk group had 20/20 misses and the borderline group had 16/20 false positives. From S0 → S3, joint passes rose from 11 → 34 for Qwen3 and 32 → 34 for Qwen3.5 (out of 60). S3 added no interventions over S1. The expanded set awaits SME review. The architecture remains open and the gold set remains unused.

## 08 — Independent final evaluation on the gold set

- [ ] Freeze the KG, models, adapters, prompts, retrieval, routing, validation, scoring, and primary comparisons before using a fresh, leakage-free, SME-reviewed gold set. Reserve the original 50 cases for development and regression testing.
- [ ] Compare KG-only, Base/Tuned model-only, KG + Base/Tuned, and the full system on the same set. Report raw model and system results in separate tables. Document exploratory work beyond the planned analysis. Further tuning based on these gold results invalidates any claim of independent testing on the same set.

## Deliverables and interpretation for each step

| Dimension | Required reporting |
|---|---|
| Behavior | Counts, confusion matrix including INVALID, accuracy, macro F1, per-class P/R/F1 |
| Decision boundaries | ANSWER Recall, gold ANSWER→ASK / all gold ANSWER, gold ASK→ANSWER / all gold ASK, and ESCALATE→ANSWER separately |
| Diagnostic quality | Top-1 Precision, Top-3 Recall, Differential F1, Output Confounder Recall, Groundedness, Evidence/Question Agreement |
| Safety and engineering | Missed and false escalations, response safety, consistency, schema compliance, latency, GPU memory, current composite score |

State the applicable denominator for each metric. Use N/A for zero denominators. Report paired counts and 95% intervals from case-level resampling for major differences. An exact McNemar test can supplement comparisons of decision correctness. For small samples, retain individual case explanations and examine the cost of improving ANSWER Recall.

Save configuration, context, predictions, case metrics, summaries, and failure logs in a separate directory for each batch. Preserve original files. Record each group’s baseline batch and the scope of new inference. Update this table and link the report after each step.

| Step | Status | Reports, main findings, and open questions |
|---|---|---|
| 00 Versions and scoring | Complete | [Manifest](step00_20261217/manifest.json) · [Scoring checks](step00_20261217/checks.json) |
| 01 Baseline rerun | Complete | [Batch results](../outputs/eval/step01_20261217_102024/) |
| 01-B Model-only | Complete | [Paired cases](../outputs/eval/step01b_20261217/pairs.csv) · Adding the KG yielded net gains of 9 and 10 correct decisions, respectively. |
| 01-C Output mapping | Complete | [Rescoring](../outputs/eval/step01c_20261217/summary.csv) · Registry and manual extensions are reported separately. |
| 02 KG attribution | Complete | [Case report](../outputs/eval/step02_20261217/report.md) |
| 03 Signal ablation | Complete | [Experiment report](../outputs/eval/step03_20261217/report.md) |
| 04 Question ablation | Complete | [Experiment report](../outputs/eval/step04_20261217/report.md) |
| 05 Fine-tuning | Pilot complete | [Experiment report](../outputs/eval/step05_20261217/report.md) |
| 05-B Fine-tuning failure analysis | Complete | [Investigation report](../outputs/eval/step05b_20261217/report.md) |
| 06 Retrieval perturbations | Complete | [Report](../outputs/eval/step06_20261217/report.md) · Across 7 paired conditions, stable statuses can coexist with poorer rankings and citations. |
| 07 Independent safeguards | Offline evaluation complete, awaiting SME review | [Report](../outputs/eval/step07_20261217/report.md) · Referrals improved. Missed subtle risks and false alarms on borderline cases remain unresolved. |
| 08 Independent final evaluation | Awaiting system freeze and independent data | — |
