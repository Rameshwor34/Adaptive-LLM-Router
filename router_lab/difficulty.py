"""Experimental prompt-only difficulty baseline for offline replay."""
import argparse, hashlib, json, math
from pathlib import Path

FEATURES = ("log_chars", "log_words", "log_digits", "log_newlines", "log_questions")

def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def features(prompt):
    return [math.log1p(len(prompt)), math.log1p(len(prompt.split())), math.log1p(sum(c.isdigit() for c in prompt)), math.log1p(prompt.count("\n")), math.log1p(prompt.count("?"))]

def load_rows(path, training=False):
    raw = Path(path).read_bytes()
    rows, ids, prompts = [], set(), set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row, dict): raise ValueError(f"line {number}: object required")
        ident, prompt = row.get("id"), row.get("prompt")
        if not isinstance(ident, str) or not ident.strip() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"line {number}: nonempty id and prompt required")
        if ident in ids or prompt in prompts: raise ValueError(f"line {number}: duplicate id or exact prompt")
        if training and (type(row.get("small_correct")) is not int or row["small_correct"] not in (0, 1)):
            raise ValueError(f"line {number}: binary small_correct required")
        if not training and any(k in row for k in ("score", "score_model_sha256", "score_source_sha256")): raise ValueError(f"line {number}: refusing to replace score")
        ids.add(ident); prompts.add(prompt); rows.append(row)
    if not rows: raise ValueError("empty input")
    return rows, hashlib.sha256(raw).hexdigest()

def sigmoid(z):
    if z >= 0: return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)

def fit(rows, source_hash):
    y = [1 - r["small_correct"] for r in rows]
    if len(set(y)) < 2: raise ValueError("training needs both small-model success and failure")
    x = [features(r["prompt"]) for r in rows]
    n, d = len(x), len(FEATURES)
    means = [sum(a[j] for a in x) / n for j in range(d)]
    scales = [math.sqrt(sum((a[j] - means[j]) ** 2 for a in x) / n) or 1.0 for j in range(d)]
    x = [[(a[j] - means[j]) / scales[j] for j in range(d)] for a in x]
    weights, bias = [0.0] * d, 0.0
    for _ in range(400):
        errors = [sigmoid(bias + sum(w * v for w, v in zip(weights, a))) - target for a, target in zip(x, y)]
        bias -= 0.2 * sum(errors) / n
        weights = [weights[j] - 0.2 * (sum(e * a[j] for e, a in zip(errors, x)) / n + 0.01 * weights[j]) for j in range(d)]
    return {"kind": "prompt_failure_v1", "features": list(FEATURES), "mean": means, "scale": scales, "weights": weights, "bias": bias, "train_sha256": source_hash, "train_ids": sorted(digest(r["id"]) for r in rows), "train_prompts": sorted(digest(r["prompt"]) for r in rows)}

def validate_model(m):
    if not isinstance(m, dict) or m.get("kind") != "prompt_failure_v1" or m.get("features") != list(FEATURES):
        raise ValueError("invalid model kind or features")
    for key in ("mean", "scale", "weights"):
        values = m.get(key)
        if not isinstance(values, list) or len(values) != len(FEATURES) or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError(f"invalid {key}")
    if any(v <= 0 for v in m["scale"]) or type(m.get("bias")) not in (int, float) or not math.isfinite(m["bias"]):
        raise ValueError("invalid scale or bias")
    for key in ("train_ids", "train_prompts"):
        if not isinstance(m.get(key), list) or not m[key] or any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in m[key]) or len(set(m[key])) != len(m[key]):
            raise ValueError(f"invalid {key}")
    if len(m["train_ids"]) != len(m["train_prompts"]):
        raise ValueError("training digest counts differ")
def predict(m, prompt):
    x = features(prompt)
    return sigmoid(m["bias"] + sum(w * ((v - a) / s) for w, v, a, s in zip(m["weights"], x, m["mean"], m["scale"])))

def score_splits(m, validation, test):
    validate_model(m)
    ids, prompts = set(m["train_ids"]), set(m["train_prompts"])
    result = []
    for rows in (validation, test):
        scored = []
        for row in rows:
            i, p = digest(row["id"]), digest(row["prompt"])
            if i in ids or p in prompts: raise ValueError("id or exact prompt overlaps across splits")
            ids.add(i); prompts.add(p)
            scored.append(dict(row, score=predict(m, row["prompt"])))
        result.append(scored)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("train"); train.add_argument("model")
    score = sub.add_parser("score")
    for name in ("model", "validation", "test", "validation_out", "test_out"): score.add_argument(name)
    args = parser.parse_args()
    if args.command == "fit":
        paths = [Path(args.train), Path(args.model)]
        if paths[0].resolve() == paths[1].resolve(): raise ValueError("input and output must differ")
        rows, source_hash = load_rows(paths[0], training=True)
        model = fit(rows, source_hash)
        validate_model(model)
        with paths[1].open("x", encoding="utf-8") as out:
            out.write(json.dumps(model, indent=2, allow_nan=False) + "\n")
    else:
        paths = [Path(getattr(args, n)) for n in ("model", "validation", "test", "validation_out", "test_out")]
        if len({p.resolve() for p in paths}) != len(paths): raise ValueError("all paths must differ")
        if paths[3].exists() or paths[4].exists(): raise FileExistsError("output already exists")
        if not all(p.parent.is_dir() for p in paths[3:]): raise FileNotFoundError("output parent directory missing")
        model_raw = paths[0].read_bytes()
        model = json.loads(model_raw.decode("utf-8"))
        val, vh = load_rows(paths[1]); test, th = load_rows(paths[2])
        val, test = score_splits(model, val, test)
        model_hash = hashlib.sha256(model_raw).hexdigest()
        for rows, source_hash in ((val, vh), (test, th)):
            for row in rows:
                row["score_model_sha256"] = model_hash
                row["score_source_sha256"] = source_hash
        rendered = ["".join(json.dumps(r, allow_nan=False) + "\n" for r in rows) for rows in (val, test)]
        try:
            with paths[3].open("x", encoding="utf-8") as v, paths[4].open("x", encoding="utf-8") as t:
                v.write(rendered[0]); t.write(rendered[1])
        except OSError as exc:
            raise OSError("output write failed; one or both new files may be incomplete; inspect before reuse") from exc

if __name__ == "__main__": main()
