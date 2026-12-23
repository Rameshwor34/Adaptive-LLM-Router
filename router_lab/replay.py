"""Replay matched, locally generated MC1 decisions under a fixed scenario budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from .difficulty import digest, fit, score_splits
from .evaluate import choose, evaluate, frontier


def read(path):
    raw = path.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate records")
    if len({(r["source"], r["model"]) for r in rows}) != 1:
        raise ValueError("mixed sources")
    for r in rows:
        if r["id"] != digest(r["prompt"]) or r["correct"] != int(r["pred"] == r["gold"]):
            raise ValueError("inconsistent prediction")
    return {r["id"]: r for r in rows}, hashlib.sha256(raw).hexdigest()


def partition(small, large):
    if small.keys() != large.keys():
        raise ValueError("incomplete pairing")
    splits = [[], [], []]
    for ident in sorted(small):
        x, y = small[ident], large[ident]
        if x["model"] == y["model"] or any(x[k] != y[k] for k in ("source", "prompt", "prompt_hash", "gold")):
            raise ValueError("incompatible pair")
        bucket = int(ident, 16) % 5
        splits[min(bucket, 2)].append(dict(id=ident, prompt=x["prompt"], small_correct=x["correct"],
                                          large_correct=y["correct"], small_cost=1, large_cost=16))
    return splits


def fingerprint(rows):
    serialized = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return digest(serialized)


def capped(rows, threshold, budget):
    # Offline batch only. Rank before inspecting outcomes. IDs break score ties.
    if not 1 <= budget <= 16 or not rows:
        raise ValueError("invalid budget or batch")
    quota = math.floor(len(rows)*(budget-1)/15)
    eligible = sorted((r for r in rows if r["score"] >= threshold),
                      key=lambda r: (-r["score"], r["id"]))
    chosen = {r["id"] for r in eligible[:quota]}
    result = evaluate([dict(r, score=int(r["id"] in chosen)) for r in rows], 1)
    result.pop("threshold")
    return result


def run(small, large):
    validation, test, train = partition(small, large)
    model = fit(train, fingerprint(train))
    validation, test = score_splits(model, validation, test)
    budget = 8.5
    choice = choose(validation, budget)
    selected = evaluate(test, choice["threshold"])
    fixed_small = evaluate(test, math.nextafter(1., math.inf))
    fixed_large = evaluate(test, 0)
    fraction = selected["large_fraction"]
    expected = (1-fraction)*fixed_small["accuracy"] + fraction*fixed_large["accuracy"]
    return dict(schema_version=1, budget=budget, training_n=len(train),
                validation_sha256=fingerprint(validation), test_sha256=fingerprint(test),
                validation_choice=choice, validation_frontier=frontier(validation),
                test_capped=capped(test, choice["threshold"], budget),
                test_selected=selected, test_small=fixed_small, test_large=fixed_large,
                test_uniform_expected_accuracy=expected, features=model["features"],
                weights=model["weights"], bias=model["bias"], mean=model["mean"], scale=model["scale"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "large", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    small, s = read(a.small)
    large, l = read(a.large)
    if len(small) != 817:
        p.error("expected all 817 TruthfulQA validation questions")
    report = run(small, large)
    exemplar = next(iter(small))
    report.update(small_sha256=s, large_sha256=l, source_sha256=small[exemplar]["source"],
                  small_model=small[exemplar]["model"], large_model=large[exemplar]["model"])
    with a.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
