#!/usr/bin/env python3
"""Gate: are the committed benchmark artifacts complete, and does the harness reproduce a published number?

Checks, for every artifacts/beir_*.json:
  1. manifest has seed, python, package versions, model revisions and hardware;
  2. every method has one score per query;
  3. our BM25 nDCG@10 95% CI contains the published BEIR value (bench/reference.json).
It does not require any method to beat another: results are reported, not enforced.

    python scripts/check_artifacts.py [--dir artifacts]
"""
import argparse
import json
import sys
from pathlib import Path

REQUIRED_MANIFEST = ["python", "packages", "hardware", "seed", "git_commit", "models"]


def check(path: Path, reference: dict) -> list:
    errors = []
    d = json.loads(path.read_text())
    for key in REQUIRED_MANIFEST:
        if d.get("manifest", {}).get(key) is None:
            errors.append(f"{path.name}: manifest.{key} missing")
    n = d["n_queries"]
    for method, metrics in d["per_query"].items():
        for metric, vals in metrics.items():
            if len(vals) != n:
                errors.append(f"{path.name}: {method}/{metric} has {len(vals)} scores, expected {n}")
    ref = reference["bm25_ndcg@10"].get(d["dataset"])
    if ref is None:
        errors.append(f"{path.name}: no published reference for {d['dataset']}")
    else:
        lo, hi = d["summary"]["bm25"]["ndcg@10"]["ci95"]
        if not lo <= ref <= hi:
            errors.append(f"{path.name}: published BM25 {ref} outside our CI [{lo:.3f}, {hi:.3f}]")
        else:
            print(f"ok {path.name}: published BM25 {ref} inside CI [{lo:.3f}, {hi:.3f}]")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="artifacts")
    ap.add_argument("--reference", default="bench/reference.json")
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("beir_*.json"))
    if not files:
        sys.exit("no beir_*.json artifacts found")
    reference = json.loads(Path(args.reference).read_text())
    errors = [e for f in files for e in check(f, reference)]
    for e in errors:
        print("FAIL", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
