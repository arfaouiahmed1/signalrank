"""Rank the example CV with the real pipeline and save it for the web app's offline copy.

    PYTHONPATH=backend:. .venv/bin/python scripts/make_example.py
"""
import json
from pathlib import Path

from app.service import Ranker

cv = Path("data/sample/cv_sample.txt").read_text(encoding="utf-8")
out = Ranker("data/jobs.jsonl").rank(cv)
if not out["reranker_available"]:
    raise SystemExit("cross-encoder did not load; not saving a partial run")
jobs = [out["jobs"][r["id"]] for r in out["methods"]["hybrid+ce"]]
keep = ("id", "title", "company", "location", "remote", "skills")
Path("frontend/src/example-run.json").write_text(
    json.dumps({"cv": cv, "jobs": [{k: j[k] for k in keep} for j in jobs]}, indent=1, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"saved {len(jobs)} jobs")
