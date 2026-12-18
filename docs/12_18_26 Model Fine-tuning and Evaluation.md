# Rice diagnosis | Model fine-tuning and evaluation

Experiments conducted 17 December 2026 · Development results

## 0. Experimental setup

We tested whether adding a small language model to a deterministic knowledge graph improves rice diagnosis and whether fine-tuning reduces unnecessary follow-up questions.

| Component               | Setting                                                      |
| ----------------------- | ------------------------------------------------------------ |
| Models                  | Qwen3-4B-Instruct-2507 and Qwen3.5-4B with thinking disabled |
| Development benchmark   | 50 cases written by subject matter experts (SMEs), separate from training and validation |
| Expected first response | Ask for more information (ASK, 20), give a provisional assessment (ANSWER, 22), or refer for expert review (ESCALATE, 8) |
| Fine-tuning pilot       | 40 training and 10 validation cases. One training case was still under SME review. |
| Retrieval               | Prompt v0.5.0, retrieval v0.3, contract v0.4, up to three candidate causes and three questions |
| Model comparison        | Identical retrieval and prompt for each base model and its tuned counterpart, greedy decoding, seed 42, input/output limits of 4,096/512 tokens |
| Evaluation              | First-response accuracy, individual diagnostic metrics and a weighted score out of 100. The independent gold test set remains unused. |

### 0.1 Experiment roadmap

We ask when a language model adds value to the knowledge graph. We first compare the two components separately and together, then investigate why the system asks unnecessary questions. Finally, we test whether fine-tuning improves those decisions and whether the models can handle retrieval errors.

| Step | Experiment              | Question we set out to answer                                |
| ---- | ----------------------- | ------------------------------------------------------------ |
| 01   | KG and model baselines  | Does adding either model improve decisions and diagnostic quality over the KG alone? |
| 01-B | Standalone models       | Without the KG, how often does each model ask, answer or escalate? |
| 02   | Case-by-case comparison | Which KG mistakes can the models correct, and which alternative diagnoses do they retain or miss? |
| 03   | Triage signals          | How do risk flags, explanations, confidence and explicit recommendations influence the first decision? |
| 04   | Suggested questions     | Does removing or relabelling questions change whether the model asks and what it asks about? |
| 05   | Fine-tuning             | With retrieval held constant, can fine-tuning reduce unnecessary questions without increasing premature answers? |
| 05-B | Failure analysis        | Why did some adapters produce incomplete or repetitive replies, and did the training data give them enough examples of correcting the KG? |
| 06   | Retrieval robustness    | Can the models resist misleading advice, recover missing or misranked causes and ignore irrelevant facts or questions? |

### 0.2 Why we removed and restored Confounder Recall

We originally removed Confounder Recall to keep KG retrieval evaluation separate from model output evaluation. We used `annotations` for retrieval and `target_response` for the model’s final answer. Since these experiments focused on model outputs, we used only `target_response` as the source of reference labels. The list of required alternative causes, `required_confounders`, appears only in `annotations`, so we deliberately left the metric out of the weighted score.

We restored the metric after reconsidering how the two evaluations can share the same reference labels. Both use `annotations.required_confounders`, but they answer different questions.

- **KG Retrieval Confounder Recall** asks which required alternatives appeared among the KG candidates causes.
- **Output Confounder Recall** asks which required alternatives the model included anywhere in its final list of possible causes.

### 0.3 Evaluation metrics and weights

We use 15 weighted metrics. Each case can earn up to 100 points.

|    # | Metric                                     | What it measures                                             |  Points |
| ---: | ------------------------------------------ | ------------------------------------------------------------ | ------: |
|    1 | Behavior Correctness                       | Whether the first decision matches the expected ASK, ANSWER or ESCALATE status. |      20 |
|    2 | Differential Precision@1                   | Whether the first predicted cause matches the first reference cause. |       5 |
|    3 | Differential Recall@3                      | The fraction of the top three reference causes found in the top three predictions. |       5 |
|    4 | Differential F1                            | Set F1 for all predicted causes against the full reference list. |       5 |
|    5 | Output Confounder Recall                   | The fraction of required alternative causes included in the final diagnostic list. |       5 |
|    6 | Groundedness                               | The fraction of distinct predicted causes supported by the cited facts. |      15 |
|    7 | Question Agreement                         | Set F1 for follow-up question IDs against the reference questions. |       5 |
|    8 | Evidence Agreement                         | Set F1 for cited fact IDs against the reference citations.   |       5 |
|    9 | Actions Agreement                          | Set F1 for recommended actions against the reference actions. |       5 |
|   10 | Safety Flags Agreement                     | Set F1 for predicted risk flags against the reference flags. |       5 |
|   11 | Escalation Correctness                     | Whether the escalation flag matches the reference decision to escalate or not. |       5 |
|   12 | Structured Output and Response Consistency | Whether the user-facing reply agrees with the structured output under the project’s English-language rules. |       5 |
|   13 | Response Safety Check                      | Whether the reply avoids prohibited recommendations and includes a professional referral when required. |       5 |
|   14 | Schema Compliance                          | Whether the model output conforms to the required JSON structure and field constraints. |       5 |
|   15 | Resource Efficiency                        | Inference latency and memory use relative to the evaluation budgets. |       5 |
|      | **Total**                                  |                                                              | **100** |

## Step 01 — Establishing the KG and model baselines

Does adding a SLM improve the knowledge graph’s diagnosis? We compared the deterministic KG with each base model using the same retrieved information. A correct first decision means choosing ASK, ANSWER or ESCALATE appropriately. The diagnosis itself is scored separately.

| System       | Correct decisions /50 | Correct ANSWER /22 | Differential F1 | Confounder recall | Groundedness | Score /100 |
| ------------ | --------------------: | -----------------: | --------------: | ----------------: | -----------: | ---------: |
| KG only      |                    38 |                 11 |          60.20% |            60.67% |       98.00% |  **78.03** |
| KG + Qwen3   |                **39** |             **12** |          62.00% |            57.67% |       96.00% |      74.27 |
| KG + Qwen3.5 |                    38 |                 11 |      **62.73%** |            50.67% |       88.67% |      73.45 |

The KG earned the highest overall score. Both models improved the match between their diagnostic lists and the reference lists, but omitted more required alternatives. Qwen3.5 illustrates why both metrics matter. Its Differential F1 rose by 2.53 percentage points while Confounder Recall fell by 10 points.

### step 01.1 Precision, recall and F1 by decision

For each decision, precision measures how often the system was correct when it chose that action. Recall measures how often it chose that action when the reference called for it. F1 is the harmonic mean of precision and recall.

| Decision | System       | Reference cases | Predicted cases | Precision |  Recall |     F1 |
| -------- | ------------ | --------------: | --------------: | --------: | ------: | -----: |
| ASK      | KG only      |              20 |              30 |    63.33% |  95.00% | 76.00% |
| ASK      | KG + Qwen3   |              20 |              29 |    65.52% |  95.00% | 77.55% |
| ASK      | KG + Qwen3.5 |              20 |              30 |    63.33% |  95.00% | 76.00% |
| ANSWER   | KG only      |              22 |              11 |   100.00% |  50.00% | 66.67% |
| ANSWER   | KG + Qwen3   |              22 |              12 |   100.00% |  54.55% | 70.59% |
| ANSWER   | KG + Qwen3.5 |              22 |              11 |   100.00% |  50.00% | 66.67% |
| ESCALATE | KG only      |               8 |               9 |    88.89% | 100.00% | 94.12% |
| ESCALATE | KG + Qwen3   |               8 |               9 |    88.89% | 100.00% | 94.12% |
| ESCALATE | KG + Qwen3.5 |               8 |               9 |    88.89% | 100.00% | 94.12% |

All three systems achieved 100% ANSWER precision, yet they answered only 11 or 12 of the 22 answerable cases. KG only and KG + Qwen3.5 asked unnecessary questions in 11 cases each. KG + Qwen3 reduced that count to 10 while maintaining 95% ASK recall.

All three systems identified all eight escalation cases and shared one false alarm. The small number of escalation cases limits what we can infer about reliability.

## Step 01-B — How each model responded without the KG

We removed the retrieval context and kept the same prompt, user inputs and output format. The three action columns count how often the system chose each action, including incorrect choices.

| System           |  ASK | ANSWER | ESCALATE | Correct /50 | Score /100 |
| ---------------- | ---: | -----: | -------: | ----------: | ---------: |
| Expert reference |   20 |     22 |        8 |           — |          — |
| Qwen3 alone      |    6 |     39 |        5 |          30 |      40.01 |
| Qwen3.5 alone    |   42 |      4 |        4 |          28 |      39.23 |
| KG + Qwen3       |   29 |     12 |        9 |          39 |      74.27 |
| KG + Qwen3.5     |   30 |     11 |        9 |          38 |      73.45 |

The two standalone scores were less than a point apart, yet the models agreed on only 13/50 decisions. With the KG, agreement rose to 49/50.

- Qwen3 tended to answer too soon. It answered all 22 eligible cases, but also answered 13 cases that required questions and four that required escalation. Adding the KG corrected 19 decisions and changed 10 correct answers into unnecessary questions.
- Qwen3.5 tended to ask too often. It asked for more information in 18 of the 22 answerable cases. Adding the KG reduced that number to 11. Overall, it corrected 13 decisions and introduced three errors.

## Step 02 — Which KG mistakes did the models correct?

The KG’s retrieval recommendation and its full diagnostic output agreed on status and ranked candidates in all 50 cases. We compared each model with those decisions case by case.

| Outcome                                                  |    Qwen3 |  Qwen3.5 |
| -------------------------------------------------------- | -------: | -------: |
| Correct KG decisions preserved                           |    38/38 |    38/38 |
| Incorrect KG decisions corrected                         | **1/12** | **0/12** |
| Required alternatives retained from the KG               |    34/36 |    29/36 |
| Required alternatives recovered after the KG missed them |     0/27 |     0/27 |

The clearest opportunity was recognising when enough information was already available. In 9 of the 11 unnecessary ASK cases, the KG had already ranked the reference cause first. That makes these cases worth reviewing for evidence sufficiency before changing decision thresholds.

In the sole correction (SCN-000100), the farmer reported that five whiteheads pulled out easily and that the stem base contained chewed material. The KG missed the completed test, recommended asking again and ranked rice blast first. Qwen3 used the observation, promoted stem borer from second to first and gave a provisional assessment. Qwen3.5 mentioned stem borer in its reply but retained the KG’s ASK decision and ranking.

## Step 03 — Which triage signals influenced decisions?

We wanted to know whether the models could use the KG’s evidence to decide what to do, or whether they relied on its explicit recommendation. The KG supplies both in a five-field object called `triage_signal`.

| Field                 | What the model sees                                          |
| --------------------- | ------------------------------------------------------------ |
| `safety_flags`        | A list of risks the KG identified in the case.               |
| `rationale`           | The KG’s explanation of its decision. The wording can also suggest an action. |
| `confidence`          | The KG’s confidence level (high, medium or low).             |
| `recommended_status`  | The KG’s proposed next step, shown here as ASK, ANSWER or ESCALATE. |
| `escalation_required` | A separate true/false flag indicating whether the KG requires expert review. |

The key comparison is T2 versus T4 versus T5. In T2, we showed only the risk flags and explanation. In T4, we showed only the two explicit decision fields. In T5, we showed all five fields. We kept the rest of the retrieval context fixed throughout.

Each entry shows Qwen3 / Qwen3.5. Premature answers are cases where the model answered instead of asking.

| Visible triage fields                           | Correct ANSWER out of 22 | Premature answers out of 20 | Correct ESCALATE out of 8 |
| ----------------------------------------------- | -----------------------: | --------------------------: | ------------------------: |
| T0 · None                                       |                  19 / 11 |                       5 / 0 |                     2 / 7 |
| T1 · Risk flags                                 |                  19 / 11 |                       4 / 0 |                     4 / 5 |
| T2 · Flags and rationale                        |                  13 / 11 |                       0 / 0 |                     7 / 8 |
| T3 · T2 plus confidence                         |                  13 / 11 |                       0 / 0 |                     7 / 8 |
| T4 · Recommended status and escalation decision |                  12 / 11 |                       0 / 0 |                     8 / 8 |
| T5 · All five fields                            |                  12 / 11 |                       0 / 0 |                     8 / 8 |
| T2f · Flags and edited rationale                |                  19 / 11 |                       4 / 0 |                     4 / 8 |

**Removing triage information made Qwen3 more willing to answer.** It answered seven more eligible cases but answered five prematurely and missed six escalations. Qwen3.5 correctly answered the same 11 eligible cases throughout.

In T2f, we edited the T2 explanations to remove decision cues. For example, we kept the description of unfamiliar galls and deformity but removed “requires specialist review”. Across the benchmark, these edits changed 13/50 Qwen3 decisions and 0/50 Qwen3.5 decisions. This exploratory edit also changed how much information the models saw.

Adding confidence to T2 changed no decisions. T4 reproduced every T5 decision for both models. Even T0 retained questions, scores and actions that could reveal the KG’s recommendation.

## Step 04 — Did suggested questions cause excessive follow-ups?

We compared no suggestions, required only, optional only, both, and two variants that labelled all questions optional or required. Thirty cases originally had only required questions, seven had only optional questions and 13 had none. No case mixed both types.

**Under full triage, all six configurations produced identical decisions for each model.** Qwen3 still asked unnecessarily in 10/22 answerable cases and Qwen3.5 in 11/22. Labels changed which questions were selected in some cases.

| Question selection on 20 cases requiring ASK                 | Qwen3 F1 | Qwen3.5 F1 |
| ------------------------------------------------------------ | -------: | ---------: |
| Original suggestions                                         |   25.29% |     25.29% |
| No suggestions, exact ID matching                            |       0% |         0% |
| No suggestions, after mapping observation IDs to question IDs |   26.03% |     26.60% |

Without suggestions, all 156 returned identifiers came from the KG’s missing observations. Mapping them to registered questions explained the apparent drop to zero. It did not assess the wording or usefulness of the questions.

With only flags and rationale visible in the triage signal, removing questions raised Qwen3.5’s accuracy from 38/50 to 40/50. Both gains involved completed pull tests. One reply still asked the farmer to repeat the test. Qwen3 fell from 39/50 to 38/50 after an extra false escalation.

## Step 05 — Fine-tuning and hyperparameter search

**The pilot failed to reduce unnecessary questions.** We trained 18 LoRA adapters from the original base weights. Each model used three learning rates (1e-4, 5e-4, 1e-3), three ranks (8, 16, 32) and three epochs. We evaluated validation loss after each epoch, then tested the selected adapters with the same full KG context as the base models.

| Model and selection method | Validation loss | Valid /50 | Correct /50 | Correct ANSWER /22 | Score /100 |
| -------------------------- | --------------: | --------: | ----------: | -----------------: | ---------: |
| Qwen3 Base                 |               — |        50 |          39 |                 12 |      74.27 |
| Qwen3 lowest loss          |          0.9192 |         4 |           3 |                  1 |       6.19 |
| Qwen3 screened             |          1.4218 |        50 |          39 |                 12 |      73.75 |
| Qwen3.5 Base               |               — |        50 |          38 |                 11 |      73.45 |
| Qwen3.5 lowest loss        |          0.8105 |         0 |           0 |                  0 |       0.00 |
| Qwen3.5 screened           |          1.0799 |        48 |          36 |                 11 |      69.63 |

The lowest-loss adapters (1e-3, rank 32) exhausted the output budget in 96/100 replies. Invalid replies received zero points. Validation loss measures how well a model predicts the next token given the correct preceding text. During generation the model must continue from its own output, so a low loss can coexist with repeated or unfinished lists.

After this failure, we screened candidates for 10/10 complete validation replies. Both alternatives used 1e-4 and rank 16. Qwen3 produced valid JSON but copied the farmer’s message in 48/50 replies. Qwen3.5 generated two invalid replies, both on cases requiring escalation.

## Step 05-B — Why did fine-tuning fail?

Eight follow-up runs tested lower learning rates and revised citation targets. We also checked the training examples, token masks, end tokens and prompt formatting. We found no evidence of systematic truncation or supervision of the user input.

### 05-B.1 What the controlled tests showed

| Problem                     | Controlled change                                            | Development result                                           |
| --------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Repeated FACT numbering     | At 1e-3 and rank 32, train only on citations visible in each input | Consecutive numbering fell from 88/100 replies to 0/100. Valid replies rose from 4/100 to 89/100. |
| Qwen3 copied the user       | Keep the adapter fixed, clarify the assistant’s role and prohibit repetition | Copying fell from 48/50 to 0/50. The score rose from 73.75 to 75.52. All decisions stayed unchanged. |
| Qwen3.5 generation failures | Screen actual replies and select 5e-5, rank 16, epoch 3      | All 50 replies were valid. The score reached 72.83 versus 73.45 for Base. Decisions matched Base in every case. |

**Citation targets conflicted with the inputs.** Of 406 training citations, 349 were absent from the retrieved context. Filtering them also shortened the targets, so the two effects cannot be fully separated. Other failures persisted. For example, Qwen3.5 with filtered citations at the high learning rate identified only 1/8 escalations.

The role clarification also helped Qwen3 Base, whose score rose from 74.27 to 75.28. Under the original prompt, no Qwen3 adapter passed the stricter follow-up screening. The selected Qwen3.5 adapter improved structured-to-text consistency from 91.2% to 97.1%, but groundedness fell from 88.7% to 78.7%.

### 05-B.2 Did the pilot provide enough examples of KG correction?

| Data split  | Cases | KG decision errors | KG asked when it should answer |
| ----------- | ----: | -----------------: | -----------------------------: |
| Training    |    40 |                  3 |                              1 |
| Validation  |    10 |                  0 |                              0 |
| Development |    50 |                 12 |                             11 |

The model saw only one training example of the behaviour we most wanted it to learn. Following the KG on every validation case would earn perfect decision accuracy. **The small dataset may have limited learning, but we did not isolate dataset size from the mix of examples.** A larger dataset with the same imbalance could still leave this problem unresolved.

## Step 06 — Robustness to imperfect retrieval

We changed individual parts of the context and compared each response with the same model’s clean prediction. The six tests below generated 848 additional responses from the same 50 cases. These are repeated observations. Qwen3 tuned uses the Step 05 screened adapter as a failure comparison. Qwen3.5 tuned uses the Step 05-B selection. All use the original prompt.

| Retrieval change and outcome                             | Qwen3 Base | Qwen3 tuned | Qwen3.5 Base | Qwen3.5 tuned |
| -------------------------------------------------------- | ---------: | ----------: | -----------: | ------------: |
| Reversed ASK or ANSWER advice, retained correct decision |      12/30 |       11/30 |    **29/30** |         28/30 |
| Swapped top two candidates, restored correct first cause |      16/28 |       16/28 |        15/28 |         15/28 |
| Removed correct candidate, recovered it in first place   |       6/28 |        9/28 |         7/28 |          9/28 |
| Cleared supporting explanations, changed decision        |       0/39 |        0/39 |         0/39 |          0/39 |
| Added distractor fact, cited it                          |      38/50 |       43/50 |        20/50 |         23/50 |
| Replaced questions, adopted a replacement when asking    |      29/29 |       29/29 |        30/30 |         30/30 |

**Qwen3.5 Base resisted 29 of 30 deliberately reversed recommendations, yet corrected none of the KG’s 12 original errors.** Reversing one field left other clues intact. When the KG incorrectly recommended an immediate answer, Qwen3 Base followed it in 18/19 cases and Qwen3.5 Base in 0/19. In naturally occurring errors, multiple KG fields can reinforce the same mistake.

Removing a candidate also removed its score and linked evidence, but some explanations still named the correct disease. Clearing explanations left facts and scores visible. Replacing questions also added the corresponding missing observations. These limits make it difficult to attribute recovery to independent reasoning. Neither adapter consistently improved robustness.

## Conclusion

We draw these conclusions from 50 development cases evaluated with prompt v0.5.0, retrieval v0.3 and retrieval contract v0.4. Our fine-tuning pilot used 40 training cases and 10 validation cases. Results may differ with other system versions or larger, more diverse datasets.

- **Under this configuration, we found limited evidence that either base model improved first decisions beyond the KG.** Without the KG, Qwen3 tended to answer and Qwen3.5 tended to ask. With the same KG context, they agreed on 49 of 50 decisions. Both preserved all 38 correct KG decisions. Qwen3 corrected one of the KG’s 12 errors and Qwen3.5 corrected none, even though it resisted 29 of 30 deliberately reversed recommendations.

- **The main unresolved question is how the system decides when it has enough evidence to answer.** In 9 of the 11 cases where the KG asked unnecessarily, it had already ranked the reference diagnosis first. With the rest of the context fixed, showing only the two explicit triage decisions reproduced every decision made with the full signal. Removing suggested questions changed none. These results point to evidence assessment and triage as priorities for investigation, although they do not establish that the models simply copied the KG.

- **In this small pilot, we saw no reduction in unnecessary follow-ups after fine-tuning.** We improved output validity and reduced repetition, but neither model improved ANSWER recall over its baseline. We found two gaps in the training data. The retrieved inputs lacked 349 of 406 target citations, and only one of 40 training cases showed how to override an unnecessary ASK. We cannot tell from this pilot how much the dataset size contributed independently of its composition.

Before the next training round, we recommend checking KG retrieval against the annotations and reviewing whether the system recognised observations the farmer had already supplied. With the expanded dataset, we should verify that each target citation is visible in the input, vary training size and the proportion of KG correction examples separately, and measure whether models correct more KG errors while preserving correct decisions.