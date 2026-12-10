# Data

- `jobs.jsonl`: 2,000 real job postings sampled (seed 0) from [lukebarousse/data_jobs](https://huggingface.co/datasets/lukebarousse/data_jobs), Apache-2.0, 2023 postings. The dataset has no description text, so a posting is title, company, location and extracted skills. Rebuild with `python scripts/fetch_jobs.py` (downloads 231 MB once).
- `sample/cv_sample.txt`: an example CV for the demo, with name and contact details removed.

The benchmark datasets (BEIR SciFact and NFCorpus, the resume-job fit labels) are downloaded at run time by `bench/` and are not stored here.
