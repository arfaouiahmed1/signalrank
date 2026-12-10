"""Ranking metrics: Precision@K, Recall@K, MRR, nDCG@K (graded)."""
import math


def precision_at_k(retrieved: list[int], relevant: set, k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for jid in retrieved[:k] if jid in relevant)
    return hits / k

def recall_at_k(retrieved: list[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for jid in retrieved[:k] if jid in relevant)
    return hits / len(relevant)

def mrr(retrieved: list[int], relevant: set) -> float:
    for i, jid in enumerate(retrieved, 1):
        if jid in relevant:
            return 1.0 / i
    return 0.0

def dcg(relevances: list[int], k: int, linear: bool = False) -> float:
    """Exponential gain (2^rel - 1) by default; linear=True uses rel, as trec_eval/BEIR do."""
    s = 0.0
    for i, rel in enumerate(relevances[:k], 1):
        gain = rel if linear else 2**rel - 1
        s += gain / math.log2(i + 1)
    return s

def ndcg_at_k(retrieved: list[int], qrels: dict[int, int], k: int, linear: bool = False) -> float:
    """qrels: doc_id -> graded relevance. retrieved ordered. linear=True matches trec_eval/BEIR."""
    rels = [qrels.get(jid, 0) for jid in retrieved]
    ideal = sorted(qrels.values(), reverse=True)
    d = dcg(rels, k, linear)
    i = dcg(ideal, k, linear)
    return d / i if i > 0 else 0.0

def evaluate_one(retrieved: list[int], qrels: dict[int, int], relevant_threshold: int = 1, k: int = 10) -> dict[str, float]:
    relevant = {jid for jid, rel in qrels.items() if rel >= relevant_threshold}
    rels_for_ndcg = qrels
    return {
        f"precision@{k}": precision_at_k(retrieved, relevant, k),
        f"recall@{k}": recall_at_k(retrieved, relevant, k),
        "mrr": mrr(retrieved, relevant),
        f"ndcg@{k}": ndcg_at_k(retrieved, rels_for_ndcg, k),
        "ndcg@5": ndcg_at_k(retrieved, rels_for_ndcg, 5),
        "precision@5": precision_at_k(retrieved, relevant, 5),
    }

def mean_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(d[k] for d in per_query) / len(per_query) for k in keys}
