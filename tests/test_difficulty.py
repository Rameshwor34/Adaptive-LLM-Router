import hashlib, json, subprocess, sys, tempfile, unittest
from pathlib import Path
from router_lab import difficulty as d

TRAIN = [{"id": "a", "prompt": "hi", "small_correct": 1}, {"id": "b", "prompt": "hello", "small_correct": 1}, {"id": "c", "prompt": "solve 123 456 with many detailed steps?", "small_correct": 0}, {"id": "d", "prompt": "compute 789 321 with multiple steps?", "small_correct": 0}]

class DifficultyTests(unittest.TestCase):
    def test_fit_and_prompt_only(self):
        m = d.fit(TRAIN, "abc")
        self.assertEqual(m, d.fit(TRAIN, "abc"))
        self.assertGreater(d.predict(m, "calculate 101 202 with many detailed steps?"), d.predict(m, "hey"))
        v = [{"id": "v", "prompt": "a new task?", "small_correct": 0, "large_correct": 1}]
        t = [{"id": "t", "prompt": "another task", "small_correct": 1, "large_correct": 0}]
        first = d.score_splits(m, v, t)[0][0]["score"]
        v[0]["small_correct"], v[0]["large_correct"] = 1, 0
        self.assertEqual(first, d.score_splits(m, v, t)[0][0]["score"])
        self.assertTrue(0 <= first <= 1)

    def test_split_guards_and_model_validation(self):
        m = d.fit(TRAIN, "abc")
        v = [{"id": "v", "prompt": "new validation"}]
        t = [{"id": "t", "prompt": "new test"}]
        for bad in ([{"id": "a", "prompt": "unseen"}], [{"id": "x", "prompt": "hi"}], [{"id": "v", "prompt": "other"}], [{"id": "z", "prompt": "new validation"}]):
            with self.assertRaises(ValueError): d.score_splits(m, v, bad)
        m["scale"][0] = 0
        with self.assertRaises(ValueError): d.score_splits(m, v, t)
        with self.assertRaises(ValueError): d.fit([TRAIN[0], TRAIN[1]], "abc")

    def test_cli_to_replay_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, model, val, test, vo, to, report = [root / name for name in ("train.jsonl", "model.json", "val.jsonl", "test.jsonl", "vo.jsonl", "to.jsonl", "report.json")]
            def put(path, rows): path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            def run(module, *args): return subprocess.run([sys.executable, "-m", module, *map(str, args)], text=True, capture_output=True)
            put(train, TRAIN)
            put(val, [{"id": "v1", "prompt": "unique val one", "small_correct": 1, "large_correct": 1, "small_cost": 1, "large_cost": 5}, {"id": "v2", "prompt": "unique val two?", "small_correct": 0, "large_correct": 1, "small_cost": 1, "large_cost": 5}])
            put(test, [{"id": "t1", "prompt": "unique test one", "small_correct": 1, "large_correct": 1, "small_cost": 1, "large_cost": 5}, {"id": "t2", "prompt": "unique test two?", "small_correct": 0, "large_correct": 1, "small_cost": 1, "large_cost": 5}])
            r = run("router_lab.difficulty", "fit", train, model)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotEqual(run("router_lab.difficulty", "fit", train, model).returncode, 0)
            r = run("router_lab.difficulty", "score", model, val, test, vo, to)
            self.assertEqual(r.returncode, 0, r.stderr)
            before = vo.read_bytes()
            row = json.loads(before.splitlines()[0])
            self.assertEqual(row["score_model_sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
            self.assertEqual(row["score_source_sha256"], hashlib.sha256(val.read_bytes()).hexdigest())
            self.assertNotEqual(run("router_lab.difficulty", "score", model, val, test, vo, to).returncode, 0)
            self.assertEqual(before, vo.read_bytes())
            r = run("router_lab.evaluate", "--validation", vo, "--test", to, "--budget", "3", "--out", report)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(report.exists())
            self.assertEqual(len(before.splitlines()), 2)

    def test_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            cases = [([TRAIN[0], TRAIN[0]], True), ([TRAIN[0], dict(TRAIN[1], prompt="hi")], True), ([dict(TRAIN[0], small_correct=True)], True), ([{"id": "x", "prompt": "ok", "score": 0.5}], False), ([{"id": "x", "prompt": "ok", "score_model_sha256": "old"}], False), ([{"id": "x", "prompt": ""}], False)]
            for rows, training in cases:
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                with self.assertRaises(ValueError): d.load_rows(path, training)
    def test_model_digest_validation(self):
        model = d.fit(TRAIN, "abc")
        d.validate_model(model)
        invalid_models = (
            dict(model, train_ids=["z" * 64] + model["train_ids"][1:]),
            dict(model, train_ids=[model["train_ids"][0]] * len(model["train_ids"])),
            dict(model, train_prompts=model["train_prompts"][:-1]),
        )
        for invalid in invalid_models:
            with self.assertRaises(ValueError):
                d.validate_model(invalid)