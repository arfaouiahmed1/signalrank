"""Run the retrieval benchmark on one BEIR dataset.

    PYTHONPATH=. .venv/bin/python -m bench.run --dataset scifact

Writes artifacts/beir_<dataset>.json: per-query scores, means with 95% bootstrap CIs,
paired differences, and a manifest of versions and hardware.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from app.evaluation.metrics import ndcg_at_k, recall_at_k

from bench import manifest, stats
from bench.data import load_beir
from bench.methods import Retrievers, model_revisions

METHODS = ["bm25", "dense", "hybrid", "hybrid+ce"]
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--limit", type=int, default=0, help="first N queries only (smoke test)")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    ds = load_beir(args.dataset)
    queries = ds.queries[: args.limit] if args.limit else ds.queries
    print(f"[bench] {ds.name}: {len(ds.docs)} docs, {len(queries)} queries")

    r = Retrievers(ds.docs, Path(".cache/bench"), ds.name)
    per_query = {m: {"ndcg@10": [], "recall@100": []} for m in METHODS}
    for q in queries:
        rel = ds.qrels[q["id"]]
        for m in METHODS:
            ranked = r.rank(m, q["text"])
            per_query[m]["ndcg@10"].append(ndcg_at_k(ranked, rel, 10, linear=True))
            per_query[m]["recall@100"].append(recall_at_k(ranked, set(rel), 100))

    summary = {}
    for m in METHODS:
        summary[m] = {}
        for metric, vals in per_query[m].items():
            mean, lo, hi = stats.bootstrap_ci(vals, seed=SEED)
            summary[m][metric] = {"mean": mean, "ci95": [lo, hi]}
    pairs = {}
    for a, b in [("hybrid", "bm25"), ("hybrid", "dense"), ("dense", "bm25"), ("hybrid+ce", "hybrid"), ("hybrid+ce", "bm25")]:
        pairs[f"{a}-{b}"] = {k: stats.paired_bootstrap(per_query[a][k], per_query[b][k], seed=SEED) for k in ["ndcg@10", "recall@100"]}

    models = model_revisions()
    out = {
        "dataset": ds.name, "n_docs": len(ds.docs), "n_queries": len(queries),
        "revisions": ds.revisions, "ndcg_gain": "linear (trec_eval / BEIR convention)",
        "summary": summary, "paired_differences": pairs, "per_query": per_query,
        "manifest": manifest.collect(SEED, {"models": models, "rerank_depth": 100}, device=models["device"]),
    }
    path = Path(args.out_dir) / f"beir_{ds.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for m in METHODS:
        s = summary[m]["ndcg@10"]
        print(f"{m:8s} nDCG@10 {s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
