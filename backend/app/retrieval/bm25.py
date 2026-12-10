import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25Index:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.corpus = [tokenize(f"{d['title']} {d['description']}") for d in docs]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, top_k: int = 100) -> list[dict]:
        if not self.bm25:
            return []
        q_tokens = tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        # argsort descending
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [{"job": self.docs[i], "score": float(scores[i]), "rank": r+1} for r, i in enumerate(idx)]
