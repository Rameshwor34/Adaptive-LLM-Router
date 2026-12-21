"""Offline, paired evaluation of a difficulty-based two-model router."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path):
    raw = Path(path).read_bytes(); rows = []; ids = set()
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip(): raise ValueError(f"line {line_no}: id required")
        if row["id"] in ids: raise ValueError("duplicate id")
        ids.add(row["id"])
        for key in ("score", "small_cost", "large_cost"):
            x = row.get(key)
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0: raise ValueError(f"line {line_no}: invalid {key}")
        if row["score"] > 1: raise ValueError("score must be in [0,1]")
        for key in ("small_correct", "large_correct"):
            if row.get(key) not in (0, 1) or isinstance(row.get(key), str): raise ValueError(f"line {line_no}: binary {key} required")
        rows.append(row)
    if not rows: raise ValueError("empty split")
    return rows, hashlib.sha256(raw).hexdigest()


def evaluate(rows, threshold):
    if not rows or not isinstance(threshold, (int, float)) or not math.isfinite(threshold): raise ValueError("invalid evaluation")
    selected = [r["score"] >= threshold for r in rows]; n = len(rows)
    quality = sum(r["large_correct"] if large else r["small_correct"] for r, large in zip(rows, selected))/n
    cost = sum(r["large_cost"] if large else r["small_cost"] for r, large in zip(rows, selected))/n
    return dict(threshold=threshold, n=n, accuracy=quality, mean_cost=cost, large_fraction=sum(selected)/n)


def candidates(rows):
    return sorted(set([0.0, math.nextafter(1.0, math.inf)] + [r["score"] for r in rows]))


def frontier(rows):
    points = [evaluate(rows, t) for t in candidates(rows)]
    # Keep strictly improving accuracy as cost increases; equal-quality points with higher cost are dominated.
    ordered = sorted(points, key=lambda p: (p["mean_cost"], -p["accuracy"], p["threshold"]))
    result = []; best = -1.0
    for point in ordered:
        if point["accuracy"] > best:
            result.append(point); best = point["accuracy"]
    return result


def choose(rows, budget):
    if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget < 0: raise ValueError("invalid budget")
    feasible = [evaluate(rows, t) for t in candidates(rows)]
    feasible = [p for p in feasible if p["mean_cost"] <= budget]
    if not feasible: raise ValueError("no threshold meets validation budget")
    return max(feasible, key=lambda p: (p["accuracy"], -p["mean_cost"], p["threshold"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", required=True); p.add_argument("--test", required=True); p.add_argument("--budget", required=True, type=float); p.add_argument("--out", required=True)
    a=p.parse_args(); paths=[Path(x).resolve() for x in (a.validation,a.test,a.out)]
    if len(set(paths)) != 3: p.error("validation, test and output must be distinct")
    val, vh=load(paths[0]); test, th=load(paths[1])
    if {r["id"] for r in val} & {r["id"] for r in test}: p.error("IDs overlap across splits")
    selected=choose(val,a.budget)
    report=dict(schema_version=1, budget=a.budget, validation_sha256=vh, test_sha256=th, validation_choice=selected, validation_frontier=frontier(val), test_selected=evaluate(test,selected["threshold"]), test_small=evaluate(test,math.nextafter(1.0,math.inf)), test_large=evaluate(test,0.0))
    paths[2].write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10),encoding="utf-8")
    print(f"Saved {paths[2]}")


if __name__ == "__main__": main()
