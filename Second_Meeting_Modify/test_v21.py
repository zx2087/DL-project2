"""Optional standard-library regression tests. No model, GPU or dataset required."""

import unittest

from v21_curriculum import WEIGHTS, allocate, bucket, candidate_pools, plans, summarize
from v21_predict import metrics, rank
from v21_reward import assess, chain_reward


class RewardTests(unittest.TestCase):
    def test_direct_and_decomposed_paths(self):
        direct = "12 × 34 = 408\n408 − 8 = 400\nFINAL: 400"
        split = "4 * 12 = 48\n12 * 30 = 360\n360 + 48 = 408\n408 - 8 = 400\nFINAL: 400"
        for text in (direct, split):
            outcome = assess(text, "12 * 34 - 8", 400)
            self.assertEqual(outcome.stage, "linked")
            self.assertAlmostEqual(outcome.score, 1.15)

    def test_unrelated_and_contradictory_equations(self):
        for work in ("6 * 68 = 408", "12 * 34 = 410\n12 * 34 = 408",
                     "12 * 34 = 408\n12 * 34 = 407", "408 - 8 = 400"):
            result = assess(work + "\nFINAL: 400", "12*34-8", 400)
            self.assertEqual(result.score, 1.0)

    def test_add_after_multiply(self):
        text = "First equation: 25 × 40 = 1,000\n1000 + 3 = 1003\nFINAL: 1003"
        self.assertEqual(assess(text, "3 + 40 * 25", 1003).stage, "linked")

    def test_operand_order_and_negative_answer(self):
        good = "2*3=6\n6-9=-3\nFINAL: -3"
        bad = "2*3=6\n9-6=-3\nFINAL: -3"
        self.assertEqual(assess(good, "2*3-9", -3).stage, "linked")
        self.assertEqual(assess(bad, "2*3-9", -3).stage, "product")

    def test_exact_dominates_partial_credit(self):
        group = ["FINAL: 4\nFINAL: 5", "FINAL: 4", "2*3=6\nFINAL: 4",
                 [{"role": "assistant", "content": "FINAL: 5"}]]
        scores = chain_reward(group, [5] * 4, ["2*3-1"] * 4)
        self.assertEqual(scores[0], 0.0)
        self.assertEqual(scores[-1], 1.0)
        self.assertTrue(all(a < b for a, b in zip(scores, scores[1:])))

    def test_unrecognized_expression_uses_final_only(self):
        self.assertEqual(assess("99*1=99\nFINAL: 10", "(3+2)*2", 10).score, 1.0)


class CurriculumTests(unittest.TestCase):
    def test_masked_samples(self):
        row = dict(expression="2*3-1", answer=5)
        mixed = [("FINAL: 5", True), ("FINAL: 7", True)]
        self.assertGreater(summarize(row, mixed)["priority"], 0)
        truncated = [("FINAL: 5", True), ("FINAL: 7", False)]
        self.assertEqual(summarize(row, truncated)["priority"], 0.0)

    def test_quota_allocation(self):
        self.assertEqual(allocate({k: range(100) for k in WEIGHTS}, 80), WEIGHTS)
        self.assertEqual(allocate({"hard": range(6)}, 6)["hard"], 6)
        with self.assertRaises(ValueError):
            allocate({"hard": range(6)}, 7)

    def test_paired_sampling(self):
        rows = [dict(id=str(i), expression=f"{i}*3-1", difficulty="hard") for i in range(30)]
        pools, quotas, questions = candidate_pools(rows, 8, 42)
        evidence = {row["id"]: {"priority": 0} for row in questions}
        first = plans(pools, quotas, evidence, 42)
        self.assertEqual(first["adaptive"], first["random"])
        chosen = questions[-1]
        evidence[chosen["id"]]["priority"] = 1.0
        second = plans(pools, quotas, evidence, 42)
        self.assertIn(chosen, second["adaptive"])
        self.assertNotIn(chosen, second["random"])
        self.assertEqual([bucket(r) for r in second["adaptive"]],
                         [bucket(r) for r in second["random"]])


class GradingTests(unittest.TestCase):
    def test_reference_wins_tie(self):
        start = dict(correct=7, invalid=1, truncated=1)
        self.assertIs(max([start, start.copy()], key=rank), start)
        self.assertGreater(rank(dict(start, correct=8, invalid=2)), rank(start))

    def test_missing_groups_and_bad_ids(self):
        row = dict(id="v", expression="2*3-1", answer="5", difficulty="hard")
        record = dict(id="v", completion="2*3=6\n6-1=5\nFINAL: 5", ended=True)
        result, hits = metrics([row], [record])
        self.assertEqual(hits, {"v"})
        self.assertEqual(result["mul_sub_first_correct"], 1)
        self.assertIsNone(result["easy"])
        with self.assertRaises(ValueError):
            metrics([row], [record, record])


if __name__ == "__main__":
    unittest.main()
