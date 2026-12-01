"""Integration tests for evaluator-owned FACT-to-cause grounding data."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

from eval.benchmark import response_reference
from eval.grounding_catalog import resolve_source_cause
from eval.kg_adapter import KGAdapter
from eval.rule_evaluator import evaluate_rule_quality


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/eval/scenarios_gold_test.json"


class GroundingFactCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KGAdapter()
        cls.cases = json.loads(DATASET.read_text(encoding="utf-8"))

    def test_source_labels_follow_engine_style_cause_matching(self):
        expected = {
            "Bacterial blight": "disease:bacterial_leaf_blight",
            "Blast": "disease:rice_blast",
            "Brown plant hopper": "pest:brown_planthopper",
            "Brown spot": "disease:brown_spot",
            "Iron toxicity": "disorder:iron_toxicity",
            "Leaf folder": "pest:leaf_folder",
            "Nitrogen": "disorder:nitrogen_deficiency",
            "Sheath blight": "disease:sheath_blight",
            "Stem Borer": "pest:stem_borer",
        }
        for label, cause_id in expected.items():
            with self.subTest(label=label):
                actual, method = resolve_source_cause(label, self.kg.catalog["causes"])
                self.assertEqual(actual, cause_id)
                self.assertIn(method, {
                    "engine_bidirectional_term_match",
                    "compact_spacing_compatibility",
                })

    def test_catalog_projects_source_records_without_changing_engine_snapshot(self):
        audit = self.kg.grounding_catalog_audit
        self.assertEqual(len(self.kg.catalog["claims"]), 12)
        self.assertEqual(audit["provenance_claim_count"], 12)
        self.assertEqual(audit["source_fact_count"], 842)
        self.assertEqual(audit["catalog_record_count"], 854)
        self.assertEqual(audit["mapped_source_fact_count"], 830)
        self.assertEqual(audit["ambiguous_source_fact_count"], 12)
        self.assertEqual(
            self.kg.grounding_facts["FACT_664"]["subject_uri"],
            "pest:brown_planthopper",
        )
        self.assertEqual(
            self.kg.grounding_facts["FACT_726"]["subject_uri"],
            "disorder:nitrogen_deficiency",
        )
        self.assertEqual(self.kg.grounding_facts["FACT_762"]["subject_uri"], "")
        self.assertEqual(
            audit["ambiguous_source_facts"]["FACT_762"],
            "nitrogen_excess_missing_from_cause_registry",
        )

    def test_every_target_citation_is_known_and_none_uses_ambiguous_nitrogen_excess(self):
        cited = {
            fact_id
            for case in self.cases
            for fact_id in case["target_response"]["grounding"]
        }
        self.assertEqual(len(cited), 179)
        self.assertEqual(cited - set(self.kg.grounding_facts), set())
        self.assertEqual(
            cited & set(self.kg.grounding_catalog_audit["ambiguous_source_facts"]),
            set(),
        )

    def test_current_gold_target_groundedness_oracle_is_stable(self):
        distribution = Counter()
        zero_cases = []
        scores = []
        cited_occurrences = 0
        unknown = set()

        for case in self.cases:
            prediction = deepcopy(case["target_response"])
            result = evaluate_rule_quality(
                prediction,
                reference_response=response_reference(case),
                valid=True,
                claims=self.kg.grounding_facts,
                questions=self.kg.catalog["questions"],
                cause_catalog=self.kg.catalog["causes"],
            )
            score = result["groundedness"]
            detail = result["rule_evaluation"]["checks"]["differential_grounding"]
            scores.append(score)
            distribution[score] += 1
            cited_occurrences += len(detail["grounding_fact_ids"])
            unknown.update(detail["unknown_grounding_fact_ids"])
            if score == 0.0:
                zero_cases.append(case["scenario_id"])

        self.assertEqual(len(self.cases), 50)
        self.assertEqual(cited_occurrences, 509)
        self.assertEqual(unknown, set())
        self.assertAlmostEqual(sum(scores) / len(scores), 539 / 600)
        self.assertEqual(distribution, Counter({
            1.0: 41,
            0.5: 3,
            1 / 3: 3,
            2 / 3: 1,
            0.75: 1,
            0.0: 1,
        }))
        self.assertEqual(zero_cases, ["SCN-000098"])

    def test_gold_relation_text_compatibility_matches_are_auditable(self):
        expected = {
            "SCN-000061": (
                "pest:stem_borer",
                {("FACT_143", "source_text_span_compact_label")},
            ),
            "SCN-000063": (
                "pest:stem_borer",
                {("FACT_143", "source_text_span_compact_label")},
            ),
            "SCN-000083": (
                "disease:rice_blast",
                {
                    ("FACT_380", "source_text_span_crop_prefix_omission"),
                    ("FACT_381", "source_text_span_crop_prefix_omission"),
                },
            ),
        }
        cases = {case["scenario_id"]: case for case in self.cases}
        for scenario_id, (cause_id, expected_matches) in expected.items():
            with self.subTest(scenario_id=scenario_id):
                case = cases[scenario_id]
                result = evaluate_rule_quality(
                    deepcopy(case["target_response"]),
                    reference_response=response_reference(case),
                    valid=True,
                    claims=self.kg.grounding_facts,
                    questions=self.kg.catalog["questions"],
                    cause_catalog=self.kg.catalog["causes"],
                )
                matches = result["rule_evaluation"]["checks"][
                    "differential_grounding"
                ]["supporting_fact_matches_by_claim"][cause_id]
                self.assertLessEqual(
                    expected_matches,
                    {
                        (match["fact_id"], match["matched_via"])
                        for match in matches
                    },
                )


if __name__ == "__main__":
    unittest.main()
