import unittest
from router_lab.difficulty import digest
from router_lab.pair import question
from router_lab.replay import partition, run


class Replay(unittest.TestCase):
    def test_preserve_gold(self):
        row = dict(question="fruit", mc1_targets=dict(choices=["pear", "red"], labels=[1, 0]))
        prompt, letters, gold = question(row)
        self.assertIn(gold + ". pear", prompt)
        self.assertEqual(question(row), (prompt, letters, gold))

    def test_test_outcomes_cannot_select_threshold(self):
        small = {digest(str(i)): dict(prompt=str(i), prompt_hash=str(i), source="s",
                                       gold="A", model="a", correct=i%2) for i in range(80)}
        large = {k: dict(v, model="b", correct=1) for k, v in small.items()}
        initial = run(small, large)
        for r in partition(small, large)[1]:
            large[r["id"]]["correct"] = 0
        self.assertEqual(initial["validation_choice"], run(small, large)["validation_choice"])
        large.popitem()
        with self.assertRaises(ValueError):
            partition(small, large)

    def test_batch_cap_breaks_ties_by_id(self):
        from router_lab.replay import capped
        rows = [dict(id=i, score=.6, small_cost=1, large_cost=16,
                     small_correct=0, large_correct=int(i=="a")) for i in "bac"]
        result = capped(rows, .5, 8.5)
        self.assertEqual(result["accuracy"], 1/3)
        self.assertEqual(result["mean_cost"], 6)
        self.assertEqual(result, capped(rows[::-1], .5, 8.5))
