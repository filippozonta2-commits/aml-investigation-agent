from unittest import TestCase
from aml.ml.metrics import evaluate


class RankingTest(TestCase):
    def test_budget_and_ties(self):
        m = evaluate([(0.9, 1, 1), (0.5, 9, 2), (0.1, 90, 1)], 100, 4, 8)
        self.assertEqual(m["one_percent"]["tp"], 1)
        self.assertEqual(m["v2_budget"]["alerts"], 1)
        self.assertEqual(m["recall_75"]["threshold"], 0.5)
        self.assertAlmostEqual(m["average_precision"], (1 + 2 * .3 + .04) / 4)

    def test_empty_budget(self):
        result = evaluate([(0.5, 100, 5)], 100, 5, 10)
        self.assertIsNone(result["one_percent"]["precision"])
        self.assertEqual(result["v2_budget"]["alerts"], 0)

    def test_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            evaluate([(0.5, 4, 1)], 5, 1, 3)
