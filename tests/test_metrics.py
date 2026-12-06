import unittest

from critic_rag.metrics import exact_match_score, normalize_answer, token_f1_score


class HotpotMetricsTests(unittest.TestCase):
    def test_reference_cases(self):
        # Expected values follow the official answer evaluator, including its edge cases.
        cases = [
            ("The   CAT!", "cat", 1, 1),
            ("the New York", "New York City", 0, 0.8),
            ("red red blue", "red blue blue", 0, 2 / 3),
            ("yes", "yes indeed", 0, 0),
            ("indeed yes", "yes", 0, 0),
            ("no", "no answer", 0, 0),
            ("noanswer", "noanswer unknown", 0, 0),
            ("noanswer unknown", "noanswer", 0, 0),
            ("YES.", "yes", 1, 1),
            ("NO!", "no", 1, 1),
            ("noanswer", "noanswer", 1, 1),
            ("", "", 1, 0),
            ("a an the", "!!!", 1, 0),
            ("", "cat", 0, 0),
            ("cat", "", 0, 0),
            ("cat-dog", "cat dog", 0, 0),
            ("“cat”", "cat", 0, 0),  # ASCII punctuation only.
        ]
        for prediction, reference, em, f1 in cases:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertEqual(exact_match_score(prediction, reference), em)
                self.assertAlmostEqual(token_f1_score(prediction, reference), f1)

    def test_normalization_order(self):
        self.assertEqual(normalize_answer(" THE,   A  cat's an toy. "), "cats toy")
