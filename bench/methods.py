"""Rankers for the benchmark. They call the same retrieval code the API serves."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.rerank.cross_encoder import get_ce_model, rerank_with_ce  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.embed import embed_texts, get_embed_model  # noqa: E402
from app.retrieval.hybrid import hybrid_search  # noqa: E402

TOP_K = 100


class Retrievers:
    """Builds BM25 and dense indexes once per corpus; rankers return doc ids, best first."""

    def __init__(self, docs: list, cache_dir: Path, name: str):
        self.docs = docs
        self.name = name
        self.bm25 = BM25Index(docs)
        self.doc_emb = self._embed_corpus(cache_dir)

    def _embed_corpus(self, cache_dir: Path) -> np.ndarray:
        model = get_embed_model()
        commit = getattr(model[0].auto_model.config, "_commit_hash", "unknown") or "unknown"
        path = cache_dir / f"emb_{self.name}_{len(self.docs)}_{commit[:8]}.npy"
        if path.exists():
            return np.load(path)
        texts = [f"{d['title']}. {d['description']}".strip(". ") for d in self.docs]
        emb = embed_texts(texts)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def bm25_results(self, query: str) -> list:
        return self.bm25.search(query, top_k=TOP_K)

    def dense_results(self, query: str) -> list:
        q = embed_texts([query])[0]
        sims = self.doc_emb @ q
        order = np.argsort(-sims)[:TOP_K]
        return [{"job": self.docs[i], "score": float(sims[i]), "rank": r + 1, "id": int(i)} for r, i in enumerate(order)]

    def hybrid_results(self, query: str) -> list:
        return hybrid_search(query, self.bm25_results(query), self.dense_results(query), top_k=TOP_K)

    def rank(self, method: str, query: str) -> list:
        if method == "bm25":
            return [r["job"]["id"] for r in self.bm25_results(query)]
        if method == "dense":
            return [r["id"] for r in self.dense_results(query)]
        if method == "hybrid":
            return [r["id"] for r in self.hybrid_results(query)]
        if method == "hybrid+ce":
            return [r["id"] for r in rerank_with_ce(query, self.hybrid_results(query), top_k=TOP_K)]
        raise ValueError(method)


def model_revisions() -> dict:
    """Resolved Hub commits of the models actually loaded. Fails loudly if the cross-encoder is missing."""
    ce = get_ce_model()
    if ce is None:
        raise RuntimeError("cross-encoder failed to load; refusing to benchmark a silent fallback")
    def commit(m):
        return getattr(m, "_commit_hash", None)

    return {
        "embed": commit(get_embed_model()[0].auto_model.config),
        "cross_encoder": commit(ce.model.config),
        "device": str(ce.model.device),
    }
