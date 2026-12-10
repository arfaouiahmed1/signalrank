"""Load BEIR datasets from pinned Hugging Face revisions."""
import csv
from dataclasses import dataclass

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Revisions recorded on 2026-12-10 from the Hub API. Change them deliberately.
BEIR = {
    "scifact": {
        "repo": "BeIR/scifact", "rev": "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "qrels_repo": "BeIR/scifact-qrels", "qrels_rev": "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    },
    "nfcorpus": {
        "repo": "BeIR/nfcorpus", "rev": "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "qrels_repo": "BeIR/nfcorpus-qrels", "qrels_rev": "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
    },
}


@dataclass
class Dataset:
    name: str
    docs: list      # [{"id": int, "title": str, "description": str}] id = position
    queries: list   # [{"id": str, "text": str}] only queries that have judgments
    qrels: dict     # query id -> {doc int id: graded relevance (>0 only)}
    revisions: dict


def load_beir(name: str, split: str = "test") -> Dataset:
    cfg = BEIR[name]
    corpus = pq.read_table(hf_hub_download(
        cfg["repo"], "corpus/corpus-00000-of-00001.parquet", repo_type="dataset", revision=cfg["rev"])).to_pylist()
    queries = pq.read_table(hf_hub_download(
        cfg["repo"], "queries/queries-00000-of-00001.parquet", repo_type="dataset", revision=cfg["rev"])).to_pylist()
    qpath = hf_hub_download(cfg["qrels_repo"], f"{split}.tsv", repo_type="dataset", revision=cfg["qrels_rev"])

    docs = [{"id": i, "title": d.get("title") or "", "description": d.get("text") or ""} for i, d in enumerate(corpus)]
    pos = {d["_id"]: i for i, d in enumerate(corpus)}
    qrels: dict = {}
    with open(qpath, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rel = int(row["score"])
            if rel > 0 and row["corpus-id"] in pos:
                qrels.setdefault(row["query-id"], {})[pos[row["corpus-id"]]] = rel
    qs = [{"id": q["_id"], "text": q["text"]} for q in queries if q["_id"] in qrels]
    return Dataset(name, docs, qs, qrels, {"corpus": cfg["rev"], "qrels": cfg["qrels_rev"]})
