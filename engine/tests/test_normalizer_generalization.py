"""Generalization tests for engine.normalizer across unseen paraphrases,
negations, and multi-turn follow-up farmer expressions.
"""

import unittest

from engine.normalizer import normalize_observations


class NormalizerGeneralizationTests(unittest.TestCase):
    def test_whitehead_pull_test_paraphrases_and_negations(self):
        pos_cases = [
            "I tugged the empty white panicles and every single one slid right out from the stem.",
            "The whiteheads separated effortlessly when I pulled them.",
            "Following up on your question: yes, the white heads pulled out very easily.",
        ]
        for text in pos_cases:
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("sign:whitehead_pulls_out_easily"), "TRUE")

        neg_cases = [
            "I tried pulling the whiteheads off, but they remain attached to the stalk.",
            "We pulled several empty panicles and they stayed firmly attached.",
            "Follow-up: the white heads do not pull out when tugged.",
        ]
        for text in neg_cases:
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("sign:whitehead_pulls_out_easily"), "FALSE")

    def test_squeeze_test_ooze_paraphrases_and_multi_turn(self):
        pos_cases = [
            "After doing the squeeze test on a cut leaf tip, a yellowish ooze comes out.",
            "Yes, when I squeezed a freshly cut leaf, milky fluid came out of it.",
            "Checking back in: yellowish ooze comes out when we squeeze the cut leaf.",
        ]
        for text in pos_cases:
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("sign:yellowish_ooze_from_cut_leaf"), "TRUE")

        neg_text = "I squeezed a freshly cut leaf tip into clean water and no ooze came out at all."
        obs = normalize_observations(neg_text)
        self.assertEqual(obs.get("sign:yellowish_ooze_from_cut_leaf"), "FALSE")

    def test_wavy_margins_and_tip_to_base_paraphrases(self):
        for text in (
            "The leaf streaks have wavy edges.",
            "I checked again and the lesions have the wavy margins you asked about.",
            "There are wavy-edged lesions along the blade.",
        ):
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("symptom:wavy_lesion_margins"), "TRUE")

        for text in (
            "The stripes are spreading down the leaf towards the base.",
            "Yellowing is moving down the leaf towards the shaft.",
            "Lesions run from the tip down towards the bottom of the blade.",
        ):
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("symptom:lesions_tip_to_base"), "TRUE")

    def test_stem_frass_and_chewed_material(self):
        for text in (
            "Inside the lower stem there was chewed, brownish material.",
            "We found chewed sawdust-like material inside the stem.",
            "When I split the stalk I saw frass and feeding tunnels.",
        ):
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("sign:stem_holes_or_larvae"), "TRUE")

    def test_yellowing_drying_conditions_and_negated_field_pattern(self):
        obs = normalize_observations(
            "My field has flooded and we get dew every morning. "
            "The leaves have become yellow and dry, and there is no circular field pattern."
        )
        self.assertEqual(obs.get("condition:flooded_field"), "TRUE")
        self.assertEqual(obs.get("condition:heavy_dew"), "TRUE")
        self.assertEqual(obs.get("symptom:leaf_yellowing"), "TRUE")
        self.assertEqual(obs.get("symptom:leaf_drying"), "TRUE")
        self.assertEqual(obs.get("field_pattern:circular_patches"), "FALSE")

    def test_negated_circular_pattern_variants(self):
        for text in (
            "There is a lack of infection in a circular field pattern.",
            "The damage is scattered, not in circular patches.",
            "There is an absence of circular pattern across the plot.",
        ):
            with self.subTest(text=text):
                obs = normalize_observations(text)
                self.assertEqual(obs.get("field_pattern:circular_patches"), "FALSE")


if __name__ == "__main__":
    unittest.main()
