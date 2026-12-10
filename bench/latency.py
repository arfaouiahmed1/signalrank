"""Per-query latency of each pipeline, measured after warm-up, single process, CPU only.

    PYTHONPATH=. .venv/bin/python -m bench.latency --dataset scifact

Run it alone: other CPU load changes the numbers. Index build time is reported separately.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from app.rerank.cross_encoder import rerank_with_ce
from app.retrieval.bm25 import BM25Index
from app.retrieval.embed import embed_texts

from bench import manifest
from bench.data import load_beir
from bench.methods import TOP_K, Retrievers, model_revisions

SEED = 0


def timed(fn, *a):
    t = time.perf_counter()
    fn(*a)
    return (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    ds = load_beir(args.dataset)
    qs = [q["text"] for q in ds.queries[: args.queries + args.warmup]]
    warm, qs = qs[: args.warmup], qs[args.warmup :]

    t = time.perf_counter()
    BM25Index(ds.docs)
    bm25_build_s = time.perf_counter() - t
    sample = [f"{d['title']}. {d['description']}" for d in ds.docs[:256]]
    embed_texts(sample[:8])  # load model before timing
    t = time.perf_counter()
    embed_texts(sample)
    embed_docs_per_s = len(sample) / (time.perf_counter() - t)

    r = Retrievers(ds.docs, Path(".cache/bench"), ds.name)

    def ce(depth):
        return lambda q: rerank_with_ce(q, r.hybrid_results(q)[:depth], top_k=depth)

    pipelines = {
        "bm25": lambda q: r.bm25_results(q),
        "dense": lambda q: r.dense_results(q),
        "hybrid": lambda q: r.hybrid_results(q),
        "hybrid+ce@20": ce(20),
        "hybrid+ce@100": ce(TOP_K),
    }
    results = {}
    for name, fn in pipelines.items():
        for q in warm:
            fn(q)
        ms = [timed(fn, q) for _ in range(args.repeats) for q in qs]
        results[name] = {
            "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(np.mean(ms)), "n": len(ms),
        }
        print(f"{name:14s} p50 {results[name]['p50_ms']:8.1f} ms  p95 {results[name]['p95_ms']:8.1f} ms")

    models = model_revisions()
    device = models["device"].split(":")[0]
    out = {
        "dataset": ds.name, "n_docs": len(ds.docs), "queries": len(qs), "warmup_queries": len(warm),
        "repeats": args.repeats, "torch_threads": torch.get_num_threads(),
        "setup": {"bm25_index_build_s": bm25_build_s, "embed_docs_per_s": embed_docs_per_s},
        "pipelines": results,
        "manifest": manifest.collect(SEED, {"models": models, "rerank_depth": TOP_K}, device=models["device"]),
    }
    path = Path(args.out_dir) / f"latency_{ds.name}_{device}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
