import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

JOBS = [
    {"id": 0, "title": "Data Engineer", "company": "A", "location": "Paris", "skills": ["python", "spark"],
     "description": "Data Engineer at A, Paris. Skills: python, spark."},
    {"id": 1, "title": "Data Analyst", "company": "B", "location": "Berlin", "skills": ["sql", "tableau"],
     "description": "Data Analyst at B, Berlin. Skills: sql, tableau."},
    {"id": 2, "title": "Machine Learning Engineer", "company": "C", "location": "Remote", "skills": ["python", "pytorch"],
     "description": "Machine Learning Engineer at C, Remote. Skills: python, pytorch."},
]
VOCAB = sorted({w for j in JOBS for w in j["description"].lower().replace(",", " ").replace(".", " ").split()})


def fake_embed(texts):
    """Bag-of-words vectors over the test vocabulary: deterministic, no model download."""
    out = np.zeros((len(texts), len(VOCAB)))
    for i, t in enumerate(texts):
        for w in t.lower().replace(",", " ").replace(".", " ").split():
            if w in VOCAB:
                out[i, VOCAB.index(w)] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


@pytest.fixture
def client(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text("\n".join(json.dumps(j) for j in JOBS), encoding="utf-8")
    monkeypatch.setenv("JOBS_PATH", str(jobs))
    monkeypatch.chdir(tmp_path)
    import app.main as main
    import app.service as service
    monkeypatch.setattr(service, "embed_texts", fake_embed)
    monkeypatch.setattr(service, "is_ce_available", lambda: False)
    monkeypatch.setattr(main, "JOBS_PATH", str(jobs))
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["jobs"] == 3 and r["reranker_available"] is False


def test_rank_returns_every_method_and_a_rank_trail(client):
    r = client.post("/rank", json={"cv_text": "python pytorch machine learning engineer", "k": 2}).json()
    assert set(r["methods"]) == {"bm25", "dense", "hybrid"}  # no cross-encoder, so no hybrid+ce
    assert r["methods"]["bm25"][0]["id"] == 2
    top = r["methods"]["hybrid"][0]["id"]
    assert r["trail"][str(top)]["bm25"] == 1 and r["jobs"][str(top)]["title"]
    assert set(r["timings_ms"]) == {"bm25", "dense", "fusion"}


def test_rank_validation(client):
    assert client.post("/rank", json={"cv_text": "short"}).status_code == 400
    assert client.post("/rank", json={"cv_text": "x" * 30, "k": 0}).status_code == 400
    assert client.post("/rank", json={"cv_text": "x" * 30_000}).status_code == 400


def test_rank_file_txt(client):
    r = client.post("/rank/file", files={"cv_file": ("cv.txt", b"python data engineer with spark experience")}, data={"k": "1"})
    assert r.status_code == 200 and len(r.json()["methods"]["bm25"]) == 1


def test_results_strips_per_query_scores(client):
    r = client.get("/results").json()
    assert set(r) == {"beir", "latency", "cvjob"}
