import csv
import json
import math
from pathlib import Path
import unittest

from router_lab.evaluate import choose, evaluate, frontier
from router_lab.replay import capped


class Reports(unittest.TestCase):
    def test_rebuild_policy_from_paired_outcomes(self):
        root = Path(__file__).resolve().parents[1] / "reports"
        report = json.loads((root / "paired.json").read_bytes())
        with (root / "outcomes.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len(rows)+report["training_n"], 817)
        val, test = [], []
        for r in rows:
            split = int(r["id"], 16) % 5
            self.assertIn(split, (0, 1))
            self.assertEqual(r["split"], ("validation", "test")[split])
            (val, test)[split].append(dict(id=r["id"], score=float(r["score"]),
                small_cost=1, large_cost=16, small_correct=int(r["small_correct"]),
                large_correct=int(r["large_correct"])))
        chosen = choose(val, report["budget"])
        self.assertEqual(chosen, report["validation_choice"])
        self.assertEqual(frontier(val), report["validation_frontier"])
        self.assertEqual(evaluate(test, chosen["threshold"]), report["test_selected"])
        self.assertEqual(evaluate(test, 0), report["test_large"])
        self.assertEqual(evaluate(test, math.nextafter(1.0, math.inf)), report["test_small"])
        self.assertEqual(capped(test, chosen["threshold"], report["budget"]), report["test_capped"])
