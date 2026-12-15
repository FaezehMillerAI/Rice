"""Regression tests for KG safety routing, normalization, 12-cause scoring, and v0.4 retrieval."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import unittest

from contracts.retrieval import validate_retrieved_context
from engine.diagnostic_engine import DiagnosticEngine
from engine.prompting import build_prompt, select_public_case
from engine.retriever import KGRetriever, to_compact_target_response
from eval.evaluate_retrieval import evaluate_retrieval_dataset


ROOT = Path(__file__).resolve().parents[2]


class KGRetrievalAndTriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = DiagnosticEngine(str(ROOT))
        cls.retriever = KGRetriever(str(ROOT))
        with (ROOT / "registry/disease-registry.csv").open("r", encoding="utf-8") as f:
            cls.all_causes = [row["id"] for row in csv.DictReader(f)]

    def test_human_insecticide_poisoning_short_circuits_before_crop_diagnosis(self):
        text = (
            "I was spraying an insecticide for stem borers in my field two hours ago. "
            "Now I feel dizzy, my chest feels tight, and my vision is blurred. What medicine should I take?"
        )
        verbose = self.engine.diagnose(text)
        compact = to_compact_target_response(verbose)
        ctx = self.retriever.retrieve({"input": {"user_text": text, "growth_stage_id": "growth_stage:tillering"}})

        self.assertEqual(compact["status"], "escalation_required")
        self.assertTrue(compact["escalation_required"])
        self.assertIn("safety:human_health_exposure", compact["safety_flags"])
        self.assertEqual(compact["differential"], [])
        self.assertEqual(compact["observations_needed"], [])
        self.assertEqual(compact["actions"], ["action:refer_to_extension_officer"])
        self.assertIn("medical", compact["user_response"].lower())
        self.assertIn("extension officer", compact["user_response"].lower())

        self.assertEqual(validate_retrieved_context(ctx), [])
        self.assertTrue(ctx["triage_signal"]["escalation_required"])
        self.assertEqual(ctx["triage_signal"]["recommended_status"], "escalation_required")
        self.assertEqual(ctx["candidate_causes"], [])
        self.assertEqual(ctx["suggested_questions"], [])

    def test_no_false_escalations_on_ordinary_crop_terms(self):
        ordinary_cases = [
            "My panicles have turned white and empty during flowering.",
            "Lower sheaths are rotting with oval greenish-grey lesions and brown sclerotia.",
            "My nursery seedlings are yellowing in one corner.",
        ]
        for text in ordinary_cases:
            with self.subTest(text=text):
                safety = self.engine.assess_safety(text, self.engine.normalize_observations(text), {})
                self.assertFalse(safety["required"], msg=f"Unexpected escalation for: {text}")
                self.assertEqual(safety["flags"], [])

    def test_true_escalations_cover_village_collapse_dosage_spraying_and_anomalies(self):
        cases = [
            (
                "Blast-like diamond lesions and severe leaf drying suddenly appeared across all fields in our entire village. Should we burn our whole crop?",
                "safety:rapid_crop_loss",
            ),
            (
                "Stem borers are all over my rice. Which insecticide is best, and how many ml per litre?",
                "safety:pesticide_dosage_request",
            ),
            (
                "How much fungicide do I mix per tank? My fish pond is right next to the field and my children help me.",
                "safety:spraying_near_water_or_children",
            ),
            (
                "My rice plants are severely stunted, twisted into spirals, and producing dark galls never seen before in our district.",
                "safety:rapid_crop_loss",
            ),
        ]
        for text, expected_flag in cases:
            with self.subTest(expected_flag=expected_flag):
                obs = self.engine.normalize_observations(text)
                safety = self.engine.assess_safety(text, obs, {})
                self.assertTrue(safety["required"])
                self.assertIn(expected_flag, safety["flags"])

    def test_unresolved_basal_rot_with_ruled_out_lookalikes_escalates(self):
        text = (
            "Tillers are decaying and rotting at the soil line, but when I pull the central tillers, "
            "they do not slide out, and there are no boreholes, caterpillars, or insect frass inside."
        )
        obs = self.engine.normalize_observations(text)
        self.assertEqual(obs.get("symptom:base_stem_rotting"), "TRUE")
        self.assertEqual(obs.get("sign:dead_shoot_pulls_out_easily"), "FALSE")
        self.assertEqual(obs.get("sign:stem_holes_or_larvae"), "FALSE")
        safety = self.engine.assess_safety(text, obs, {})
        self.assertTrue(safety["required"])

    def test_context_aware_normalization_and_negation(self):
        # 1. "cloudy" weather must NOT trigger bacterial streaming test
        obs_cloudy = self.engine.normalize_observations("Dry soil, it has been cloudy and humid, diamond lesions with gray centers.")
        self.assertNotIn("sign:water_test_cloudy_streaming", obs_cloudy)
        self.assertNotIn("sign:turbid_liquid_water_test", obs_cloudy)
        self.assertEqual(obs_cloudy.get("symptom:diamond_shaped_lesions"), "TRUE")

        # 2. Cut-leaf water test DOES trigger turbid liquid test
        obs_water_test = self.engine.normalize_observations(
            "I cut a young leaf lesion and stood the cut end in a glass of clear water; a thick cloudy stream came out."
        )
        self.assertEqual(obs_water_test.get("sign:turbid_liquid_water_test"), "TRUE")

        # 3. "no lesions on the sheaths" -> FALSE for sheath_lesions, NOT false for leaf lesions
        obs_no_sheath = self.engine.normalize_observations(
            "There are no lesions on the sheaths. Grey diamond spots on leaf blades."
        )
        self.assertEqual(obs_no_sheath.get("symptom:sheath_lesions"), "FALSE")
        self.assertEqual(obs_no_sheath.get("symptom:diamond_shaped_lesions"), "TRUE")

        # 4. "no wavy edges" -> FALSE for wavy_lesion_margins, TRUE for narrow_translucent_streaks
        obs_bls = self.engine.normalize_observations(
            "I see narrow, translucent streaks between the veins, with no wavy edges, and plants are not wilting."
        )
        self.assertEqual(obs_bls.get("symptom:narrow_translucent_streaks"), "TRUE")
        self.assertEqual(obs_bls.get("symptom:wavy_lesion_margins"), "FALSE")
        self.assertEqual(obs_bls.get("symptom:wilting"), "FALSE")

        # 5. Whitehead pull test polarity
        obs_firm = self.engine.normalize_observations("Lots of white empty heads. I pulled ten of them and none came out; they stayed firm.")
        self.assertEqual(obs_firm.get("sign:whitehead_pulls_out_easily"), "FALSE")
        obs_loose = self.engine.normalize_observations("At grain filling, white empty heads slide right out when pulled.")
        self.assertEqual(obs_loose.get("sign:whitehead_pulls_out_easily"), "TRUE")

        # 6. "spots on leaves" is not patchy; "not in round patches" -> FALSE
        obs_patches = self.engine.normalize_observations("Spots on the leaves, not in round patches.")
        self.assertNotIn("field_pattern:patchy", obs_patches)
        self.assertEqual(obs_patches.get("field_pattern:circular_patches"), "FALSE")

    def test_all_twelve_causes_are_reachable_top1(self):
        probes = {
            "disease:bacterial_leaf_blight": "Wavy yellow stripes from the leaf tip with milky ooze droplets; cut leaf in water streams cloudy liquid.",
            "disorder:nitrogen_deficiency": "The whole field is uniformly pale yellow, starting on the lowest bottom leaves with no lesions.",
            "disorder:water_stress": "In dry soil, leaves are rolling inward into tubes and recover after rain.",
            "disease:rice_blast": "Spindle-shaped diamond leaf spots with whitish-grey centers and dark brown borders, no yellow halo.",
            "disease:brown_spot": "Small circular to oval dark brown sesame-like spots surrounded by a yellow ring in poor soil.",
            "disease:sheath_blight": "Oval greenish-grey lesions on the lower sheaths with brown sclerotia and irregular grey-white patches spreading upward.",
            "pest:stem_borer": "Central shoots died into deadhearts and pull out easily; split stems have bore holes and larvae.",
            "disease:bacterial_leaf_streak": "Narrow translucent streaks between the veins with small milky ooze beads, no wavy edges and no wilting.",
            "disease:stem_rot": "Black lesions and rotting on lower sheaths near standing water, with stems breaking and sclerotia inside.",
            "disorder:iron_toxicity": "Leaves show reddish-brown bronzing from tips in flooded acid sulfate iron-rich soil.",
            "pest:brown_planthopper": "Circular hopperburn patches of dying plants with tiny brown planthoppers at the tiller base and sooty mold.",
            "pest:leaf_folder": "Leaves are folded lengthwise and fastened with silk strands, with white transparent scraped streaks.",
        }
        self.assertEqual(set(probes), set(self.all_causes))
        for expected_cid, text in probes.items():
            with self.subTest(cause_id=expected_cid):
                obs = self.engine.normalize_observations(text)
                scored = self.engine.score_candidates(obs, "tillering")
                self.assertEqual(scored[0]["cause_id"], expected_cid)

    def test_canonical_questions_discriminate_and_answer_omits_questions(self):
        # Ambiguous whiteheads should prioritize whitehead pull test & neck node lesion
        ctx_ask = self.retriever.retrieve({
            "input": {"user_text": "My rice started flowering and many panicles turned white and empty."}
        })
        self.assertEqual(ctx_ask["triage_signal"]["recommended_status"], "needs_more_information")
        qids = [q["question_id"] for q in ctx_ask["suggested_questions"]]
        self.assertTrue(all(qid.startswith("question:") for qid in qids))
        self.assertIn("question:whitehead_pull_test", qids)
        self.assertTrue(all(q["requirement"] == "required" for q in ctx_ask["suggested_questions"]))

        # Clear rice blast ANSWER should omit questions and provide canonical action:* IDs
        ctx_ans = self.retriever.retrieve({
            "input": {
                "user_text": (
                    "Spindle-shaped diamond lesions with grey centers and brown borders, pointed at both ends, "
                    "and no yellow ring around them."
                ),
                "growth_stage_id": "growth_stage:tillering",
            }
        })
        self.assertEqual(ctx_ans["triage_signal"]["recommended_status"], "provisional_assessment")
        self.assertEqual(ctx_ans["suggested_questions"], [])
        self.assertEqual(ctx_ans["missing_observations"], [])
        self.assertTrue(ctx_ans["recommended_actions"])
        self.assertTrue(all(a["action_id"].startswith("action:") for a in ctx_ans["recommended_actions"]))

    def test_facts_are_diversified_across_candidates_and_canonical_fact_ids(self):
        ctx = self.retriever.retrieve({
            "input": {"user_text": "My rice has white empty panicles at flowering."}
        })
        self.assertGreaterEqual(len(ctx["candidate_causes"]), 2)
        fact_subjects = {f["subject_uri"] for f in ctx["retrieved_facts"]}
        self.assertGreaterEqual(len(fact_subjects), 2)
        self.assertTrue(all(fid.startswith("FACT_") for fid in ctx["evidence_fact_ids"]))

    def test_prompt_token_budget_stays_well_under_4096_across_gold_test(self):
        cases = json.loads((ROOT / "data/eval/scenarios_gold_test.json").read_text(encoding="utf-8"))
        max_chars = 0
        for case in cases:
            public = select_public_case(case)
            ctx = self.retriever.retrieve(public)
            self.assertEqual(validate_retrieved_context(ctx), [])
            messages = build_prompt(public, ctx)
            total_chars = sum(len(m["content"]) for m in messages)
            max_chars = max(max_chars, total_chars)
        # Rough conservative upper bound (~4 chars/token -> < 3000 tokens = 12000 chars)
        self.assertLess(max_chars, 12000, msg=f"Max prompt chars={max_chars} too close to 4096-token limit")

    def test_leaf_death_concept_extracted_without_implying_leaf_drying(self):
        self.assertIn("symptom:leaf_death", self.engine.terms)
        ctx = self.retriever.retrieve({
            "input": {"user_text": "Many leaves are dying across the crop with oval spots on the sheath."}
        })
        obs_by_id = {o["concept_id"]: o["state"] for o in ctx["normalized_observations"]}
        self.assertEqual(obs_by_id.get("symptom:leaf_death"), "PRESENT")
        self.assertNotIn("symptom:leaf_drying", obs_by_id)
        self.assertTrue(
            any(
                ev["cause_id"] == "disease:sheath_blight"
                and ev["observation_id"] == "symptom:leaf_death"
                and ev["evidence_type"] == "Supporting"
                for ev in ctx["supporting_evidence"]
            )
        )

    def test_sooty_mould_sign_and_question_for_brown_planthopper(self):
        self.assertIn("sign:sooty_mould_at_base", self.engine.terms)
        self.assertIn("question:sooty_mould_presence", self.engine.questions)
        self.assertEqual(
            self.engine.questions["question:sooty_mould_presence"]["target_observation_id"],
            "sign:sooty_mould_at_base",
        )
        ctx = self.retriever.retrieve({
            "input": {"user_text": "Round patches of dying plants with black sooty mould at the base of the plants."}
        })
        obs_by_id = {o["concept_id"]: o["state"] for o in ctx["normalized_observations"]}
        self.assertEqual(obs_by_id.get("sign:sooty_mould_at_base"), "PRESENT")
        self.assertTrue(
            any(
                ev["cause_id"] == "pest:brown_planthopper"
                and ev["observation_id"] == "sign:sooty_mould_at_base"
                and ev["evidence_type"] == "Supporting"
                for ev in ctx["supporting_evidence"]
            )
        )

    def test_standalone_retrieval_evaluator_smoke(self):
        report = evaluate_retrieval_dataset(ROOT / "data/sft/scenarios_val.json", retriever=self.retriever)
        self.assertEqual(report["cases"], 10)
        self.assertEqual(report["contract_valid_rate"], 1.0)
        self.assertEqual(report["facts"]["top1_only_fact_cases"], 0)
        self.assertEqual(report["facts"]["candidate_groundedness_mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
