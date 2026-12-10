#!/usr/bin/env python3
"""Build data/jobs.jsonl: a seeded sample of real job postings from lukebarousse/data_jobs (Apache-2.0).

    python scripts/fetch_jobs.py [--n 2000]

Downloads the 231 MB CSV once into the Hugging Face cache and keeps only the sample.
The dataset has no description text, so a posting is title, company, location and the
extracted skills list. There is no synthetic fallback: if the download fails, this fails.
"""
import argparse
import ast
import csv
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REV = "lukebarousse/data_jobs", "ed776e5a0a8c40ea9d5efbd800772ae52e140f3e"
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data/jobs.jsonl")
    args = ap.parse_args()

    path = hf_hub_download(REPO, "data_jobs.csv", repo_type="dataset", revision=REV)
    rng = random.Random(SEED)
    pool_size, pool, seen_keys, seen = args.n * 2, [], set(), 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row["job_skills"] or not row["job_title"] or not row["company_name"]:
                continue
            key = (row["job_title"], row["company_name"], row["job_location"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            seen += 1
            if len(pool) < pool_size:
                pool.append(row)
            elif (j := rng.randrange(seen)) < pool_size:
                pool[j] = row
    sample = sorted(pool[: args.n], key=lambda r: (r["job_title"], r["company_name"], r["job_location"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(sample):
            skills = ast.literal_eval(r["job_skills"])
            job = {
                "id": i, "title": r["job_title"], "company": r["company_name"], "location": r["job_location"],
                "country": r["job_country"], "remote": r["job_work_from_home"] == "True", "skills": skills,
                "description": f"{r['job_title']} at {r['company_name']}, {r['job_location']}. Skills: {', '.join(skills)}.",
                "source": f"{REPO}@{REV[:8]}",
            }
            f.write(json.dumps(job, ensure_ascii=False) + "\n")
    print(f"wrote {len(sample)} of {seen} unique postings to {out}")


if __name__ == "__main__":
    main()
