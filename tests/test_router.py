import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from router_lab.evaluate import load, evaluate, choose, frontier


def row(id, score, small, large):
    return dict(id=id, score=score, small_correct=small, large_correct=large, small_cost=1, large_cost=5)


class RouterTests(unittest.TestCase):
    def setUp(self): self.rows=[row("a",.1,1,1),row("b",.9,0,1)]

    def test_selection_under_budget(self):
        p=choose(self.rows,3)
        self.assertEqual(p["threshold"],.9)
        self.assertEqual(p["accuracy"],1)
        self.assertEqual(p["mean_cost"],3)
        self.assertEqual(p["large_fraction"],.5)
        with self.assertRaises(ValueError): choose(self.rows,.5)

    def test_baselines_and_frontier(self):
        self.assertEqual(evaluate(self.rows,0)["large_fraction"],1)
        self.assertEqual(evaluate(self.rows,math.nextafter(1,math.inf))["accuracy"],.5)
        f=frontier(self.rows)
        self.assertEqual([(p["mean_cost"],p["accuracy"]) for p in f],[(1,.5),(3,1)])

    def test_ties_not_split(self):
        rows=[row("a",.5,0,1),row("b",.5,0,1)]
        self.assertEqual(evaluate(rows,.5)["large_fraction"],1)
        self.assertEqual(choose(rows,1)["large_fraction"],0)

    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.jsonl"; r=row("a",float("nan"),1,1)
            p.write_text(json.dumps(r),encoding="utf-8")
            with self.assertRaises(ValueError): load(p)
            r=row("a",.2,1,1); p.write_text(json.dumps(r)+chr(10)+json.dumps(r),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"duplicate"): load(p)

    def test_cli_heldout(self):
        with tempfile.TemporaryDirectory() as d:
            val=Path(d)/"validation.jsonl"; test=Path(d)/"test.jsonl"; out=Path(d)/"report.json"
            val.write_text(chr(10).join(json.dumps(r) for r in self.rows),encoding="utf-8")
            test.write_text(chr(10).join(json.dumps(r) for r in [row("c",.2,1,1),row("d",.95,0,1)]),encoding="utf-8")
            args=[sys.executable,"-m","router_lab.evaluate","--validation",str(val),"--test",str(test),"--budget","3","--out",str(out)]
            subprocess.run(args,check=True)
            report=json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["test_selected"]["accuracy"],1)
            self.assertEqual(report["validation_choice"]["threshold"],.9)
            test.write_text(val.read_text(encoding="utf-8"),encoding="utf-8")
            self.assertNotEqual(subprocess.run(args,capture_output=True).returncode,0)


if __name__ == "__main__": unittest.main()
