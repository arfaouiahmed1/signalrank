"""CV <-> job ranking on pairs labelled by a third party (No / Potential / Good fit).

    DEVICE=cpu PYTHONPATH=backend:. .venv/bin/python -m bench.cvjob

Setting: each query (a resume, or a job) has a pool of candidates that carry a label.
Methods rank that pool and are scored with nDCG@5 (linear gain No=0, Potential=1, Good=2).
Unlabelled pairs are never treated as negatives. Queries whose pool has no label variation
are dropped (their nDCG is trivially 1). A seeded random ordering is the floor to beat.

Data: cnamuangtoun/resume-job-description-fit, test split. The dataset declares no licence and
no labelling procedure, so it is downloaded at run time and never committed.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from app.evaluation.metrics import ndcg_at_k
from app.rerank.cross_encoder import rerank_with_ce
from app.retrieval.embed import embed_texts
from app.retrieval.hybrid import rrf_fuse
from huggingface_hub import hf_hub_download

from bench import manifest, stats
from bench.methods import Retrievers, model_revisions

REPO, REV = "cnamuangtoun/resume-job-description-fit", "08978e21714984bb417547d2c0f9b477f5298163"
GAIN = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
METHODS = ["random", "bm25", "dense", "hybrid", "hybrid+ce"]
K = 5
SEED = 0


def load_pairs():
    csv.field_size_limit(10**9)
    path = hf_hub_download(REPO, "test.csv", repo_type="dataset", revision=REV)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    resumes, jobs = {}, {}
    pairs = []
    for r in rows:
        ri = resumes.setdefault(r["resume_text"], len(resumes))
        ji = jobs.setdefault(r["job_description_text"], len(jobs))
        pairs.append((ri, ji, GAIN[r["label"]]))
    return list(resumes), list(jobs), pairs


def docs_of(texts):
    return [{"id": i, "title": "", "description": t} for i, t in enumerate(texts)]


def make_ranker(doc_texts, cache_dir, name):
    docs = docs_of(doc_texts)
    r = Retrievers(docs, cache_dir, name)
    n = len(docs)

    def rank(method, query, pool):
        pool_set = set(pool)
        if method == "random":
            order = list(pool)
            random.Random(f"{SEED}-{query[:64]}").shuffle(order)
            return order
        bm = [x for x in r.bm25.search(query, top_k=n) if x["job"]["id"] in pool_set]
        bm = [{"job": x["job"], "id": x["job"]["id"], "rank": i + 1} for i, x in enumerate(bm)]
        q = embed_texts([query])[0]
        sims = r.doc_emb @ q
        dn = [{"job": docs[i], "id": int(i), "rank": 0} for i in np.argsort(-sims) if int(i) in pool_set]
        for i, x in enumerate(dn):
            x["rank"] = i + 1
        if method == "bm25":
            return [x["id"] for x in bm]
        if method == "dense":
            return [x["id"] for x in dn]
        fused = rrf_fuse([bm, dn], k=60)
        if method == "hybrid":
            return [x["id"] for x in fused]
        return [x["id"] for x in rerank_with_ce(query, fused, top_k=len(fused))]

    return rank


def run_direction(name, queries, docs_texts, pools, cache_dir):
    """queries: list of query texts by id; pools: query id -> {doc id: gain}."""
    rank = make_ranker(docs_texts, cache_dir, name)
    kept = [q for q, p in pools.items() if len(p) >= 2 and len(set(p.values())) > 1]
    per_query = {m: [] for m in METHODS}
    for q in kept:
        for m in METHODS:
            per_query[m].append(ndcg_at_k(rank(m, queries[q], list(pools[q])), pools[q], K, linear=True))
    summary = {m: dict(zip(["mean", "lo", "hi"], stats.bootstrap_ci(v, seed=SEED), strict=True)) for m, v in per_query.items()}
    pairs = {f"{a}-{b}": stats.paired_bootstrap(per_query[a], per_query[b], seed=SEED)
             for a, b in [("bm25", "random"), ("dense", "random"), ("hybrid", "bm25"), ("hybrid", "dense"),
                          ("hybrid+ce", "hybrid"), ("dense", "bm25")]}
    sizes = [len(pools[q]) for q in kept]
    return {"n_queries": len(kept), "n_dropped_no_variation": len(pools) - len(kept),
            "pool_size_mean": float(np.mean(sizes)), "per_query": per_query, "summary": summary,
            "paired_differences": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    resumes, jobs, pairs = load_pairs()
    by_job, by_resume = defaultdict(dict), defaultdict(dict)
    for ri, ji, g in pairs:
        by_job[ji][ri] = g
        by_resume[ri][ji] = g
    cache = Path(".cache/bench")
    out = {
        "dataset": {"repo": REPO, "revision": REV, "split": "test", "pairs": len(pairs),
                    "resumes": len(resumes), "jobs": len(jobs), "gain": GAIN, "metric": f"nDCG@{K} (linear gain)",
                    "licence": "none declared", "label_procedure": "undocumented"},
        "resume_to_jobs": run_direction("cvjob_jobs", resumes, jobs, by_resume, cache),
        "job_to_resumes": run_direction("cvjob_resumes", jobs, resumes, by_job, cache),
    }
    models = model_revisions()
    out["manifest"] = manifest.collect(SEED, {"models": models}, device=models["device"])
    path = Path(args.out_dir) / "cvjob.json"
    path.write_text(json.dumps(out, indent=1))
    for d in ["resume_to_jobs", "job_to_resumes"]:
        print(d, out[d]["n_queries"], "queries, mean pool", round(out[d]["pool_size_mean"], 1))
        for m, s in out[d]["summary"].items():
            print(f"  {m:10s} {s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]")
    print("wrote", path)


if __name__ == "__main__":
    main()
