"""Ranking service. Every stage runs once per request; each method is a view of those stages."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from app.rerank.cross_encoder import is_ce_available, rerank_with_ce
from app.retrieval.bm25 import BM25Index
from app.retrieval.embed import embed_texts
from app.retrieval.hybrid import hybrid_search

TOP_K = 100


def _doc_text(job: dict) -> str:
    return f"{job['title']}. {job['description']}"


class Ranker:
    def __init__(self, jobs_path: str, cache_dir: str = ".cache"):
        raw = Path(jobs_path).read_bytes()
        self.jobs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if not self.jobs:
            raise RuntimeError(f"{jobs_path} has no jobs; run python scripts/fetch_jobs.py")
        self.by_id = {j["id"]: j for j in self.jobs}
        self.bm25 = BM25Index(self.jobs)
        cache = Path(cache_dir) / f"jobs_emb_{hashlib.sha256(raw).hexdigest()[:12]}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = embed_texts([_doc_text(j) for j in self.jobs])
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)
        self.has_reranker = is_ce_available()

    def dense_search(self, query: str, top_k: int) -> list:
        sims = self.emb @ embed_texts([query])[0]
        order = np.argsort(-sims)[:top_k]
        return [{"job": self.jobs[i], "id": self.jobs[i]["id"], "score": float(sims[i]), "rank": r + 1}
                for r, i in enumerate(order)]

    def rank(self, cv_text: str, k: int = 10, rerank_depth: int = 20) -> dict:
        """Returns the top k per method, the jobs they mention, and each job's rank at every stage."""
        depth = max(k, min(rerank_depth, TOP_K))
        timings = {}

        def timed(name, fn):
            t = time.perf_counter()
            out = fn()
            timings[name] = round((time.perf_counter() - t) * 1000, 1)
            return out

        bm25 = timed("bm25", lambda: [{"job": r["job"], "id": r["job"]["id"], "score": r["score"], "rank": r["rank"]}
                                      for r in self.bm25.search(cv_text, top_k=TOP_K)])
        dense = timed("dense", lambda: self.dense_search(cv_text, TOP_K))
        fused = timed("fusion", lambda: hybrid_search(cv_text, bm25, dense, top_k=TOP_K))
        methods = {
            "bm25": [{"id": r["id"], "score": r["score"]} for r in bm25[:k]],
            "dense": [{"id": r["id"], "score": r["score"]} for r in dense[:k]],
            "hybrid": [{"id": r["id"], "score": r["rrf_score"]} for r in fused[:k]],
        }
        reranked = []
        if self.has_reranker:
            reranked = timed("rerank", lambda: rerank_with_ce(cv_text, fused[:depth], top_k=depth))
            methods["hybrid+ce"] = [{"id": r["id"], "score": r["ce_score"]} for r in reranked[:k]]

        ranks = {"bm25": bm25, "dense": dense, "hybrid": fused, "hybrid+ce": reranked}
        shown = {m_["id"] for ms in methods.values() for m_ in ms}
        trail = {i: {name: next((n + 1 for n, r in enumerate(lst) if r["id"] == i), None)
                     for name, lst in ranks.items()} for i in shown}
        return {
            "k": k, "rerank_depth": depth, "reranker_available": self.has_reranker,
            "timings_ms": timings, "methods": methods,
            "jobs": {i: self.by_id[i] for i in shown}, "trail": trail,
        }
