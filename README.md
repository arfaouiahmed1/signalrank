# SignalRank

Rank jobs against a CV with BM25, MiniLM embeddings, rank fusion and a cross-encoder reranker, and measure each stage instead of assuming it helps.

The retrieval code in `backend/app/` serves the API and the benchmark in `bench/`, so the numbers below describe the code that runs. Every figure on this page is generated from `artifacts/*.json` by `scripts/make_readme.py`, and CI fails when the two disagree.

## Why this exists

Job-matching demos usually stack BM25, embeddings and a reranker, then justify the stack with a single example query or a leaderboard number measured on someone else's data. Every extra stage costs latency and code, and nobody shows whether it paid for itself.

This project asks one narrow question: **when you rank jobs against a CV, which stages earn their cost, and how sure can you be?** It answers with fixed seeds, confidence intervals, a check against published numbers, and labels written by other people.

What the runs show (tables below):

- Fusing BM25 with MiniLM embeddings beat either alone on both public benchmarks, so a hybrid first stage is the safe default.
- On resume–job labels the gaps between methods are small and the leader depends on the direction. Hybrid does not beat BM25 for resume → jobs, so a result from public benchmarks does not carry over automatically.
- The cross-encoder is the costliest stage and the least reliable: it helped on one of the four comparisons and costs far more time than everything before it. Measure it on your own labels before paying for it.

It is also a portfolio piece: I built it to learn how to evaluate retrieval honestly, including reporting the results that did not go my way.

## Results

### 1. Does the pipeline work? BEIR check

Before trusting the harness on CVs, it runs on two public datasets with human relevance judgements: SciFact (scientific claims) and NFCorpus (medical queries). My BM25 should land near the figure published in the BEIR paper (Table 2), and it does: the published value sits inside the confidence interval on both. The paper also reports BM25 plus a cross-encoder; my hybrid plus cross-encoder lands close to it, though the first stage differs.

<!-- BEGIN:beir -->
| nDCG@10 (95% CI) | SciFact (300 queries) | NFCorpus (323 queries) |
|---|---:|---:|
| BM25 | 0.652 [0.606, 0.698] | 0.307 [0.273, 0.341] |
| MiniLM dense | 0.648 [0.603, 0.693] | 0.318 [0.284, 0.352] |
| Hybrid (RRF) | 0.684 [0.639, 0.727] | 0.334 [0.300, 0.368] |
| Hybrid + cross-encoder | 0.685 [0.640, 0.729] | 0.352 [0.317, 0.388] |
| BM25, published (BEIR paper) | 0.665 | 0.325 |
| BM25 + cross-encoder, published (BEIR paper; different first stage) | 0.688 | 0.350 |

Paired bootstrap over queries; an interval that excludes 0 is a real difference at this sample size.

| Paired difference in nDCG@10 (95% CI) | SciFact | NFCorpus |
|---|---:|---:|
| Hybrid minus BM25 | +0.032 [+0.010, +0.053] | +0.027 [+0.014, +0.040] |
| Hybrid minus dense | +0.036 [+0.007, +0.064] | +0.016 [+0.002, +0.031] |
| Dense minus BM25 | -0.004 [-0.042, +0.034] | +0.011 [-0.012, +0.033] |
| Cross-encoder rerank minus hybrid | +0.001 [-0.028, +0.031] | +0.018 [+0.005, +0.032] |
<!-- END:beir -->

Hybrid fusion beats either retriever alone on both datasets. The cross-encoder helps on NFCorpus and does nothing measurable on SciFact.

### 2. CVs and jobs, on labels I did not write

The [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) test split has 1,759 resume–job pairs graded No, Potential or Good fit. For each resume (or job), every method ranks only the candidates that have a label; unlabelled pairs are not counted as irrelevant. A seeded random order is the floor.

<!-- BEGIN:cvjob -->
| nDCG@5 (95% CI) | Resume → jobs (275 queries, pool ≈5) | Job → resumes (61 queries, pool ≈28) |
|---|---:|---:|
| Random order | 0.726 [0.698, 0.752] | 0.511 [0.441, 0.580] |
| BM25 | 0.777 [0.750, 0.803] | 0.623 [0.545, 0.700] |
| MiniLM dense | 0.754 [0.727, 0.780] | 0.695 [0.629, 0.757] |
| Hybrid (RRF) | 0.775 [0.749, 0.800] | 0.658 [0.585, 0.729] |
| Hybrid + cross-encoder | 0.762 [0.733, 0.790] | 0.618 [0.548, 0.686] |

| Paired difference in nDCG@5 (95% CI) | Resume → jobs | Job → resumes |
|---|---:|---:|
| BM25 minus random | +0.051 [+0.024, +0.078] | +0.112 [+0.014, +0.210] |
| Dense minus random | +0.028 [+0.002, +0.055] | +0.184 [+0.092, +0.273] |
| Hybrid minus BM25 | -0.002 [-0.013, +0.010] | +0.035 [-0.009, +0.079] |
| Hybrid minus dense | +0.021 [+0.002, +0.041] | -0.037 [-0.083, +0.009] |
| Cross-encoder rerank minus hybrid | -0.013 [-0.036, +0.010] | -0.040 [-0.098, +0.019] |
<!-- END:cvjob -->

BM25 and dense both beat random. The gaps between methods are small, and hybrid does not beat BM25 for resume → jobs. The cross-encoder (trained on short MS MARCO web queries) does not help on long CVs.

### 3. Latency

Per query on the SciFact corpus, one process, models already loaded.

<!-- BEGIN:latency -->
| Per query, ms | CPU p50 | CPU p95 | GPU p50 | GPU p95 |
|---|---:|---:|---:|---:|
| BM25 | 11 | 20 | 12 | 21 |
| Dense (embed query + dot product) | 8 | 13 | 9 | 13 |
| Hybrid | 29 | 89 | 30 | 52 |
| Hybrid + cross-encoder, top 20 | 1033 | 1199 | 70 | 87 |
| Hybrid + cross-encoder, top 100 | 4966 | 5607 | 229 | 251 |
<!-- END:latency -->

Reranking is the expensive stage: 100 candidates cost far more than the whole first-stage search.

## Reproduce

```bash
make reproduce
```

This builds a Python 3.12 environment with [uv](https://docs.astral.sh/uv/), downloads about 3 GB (CUDA PyTorch, two ~90 MB models, the datasets), runs every benchmark, rewrites the tables above and runs the checks. It uses a CUDA GPU when one is present. Without one, the cross-encoder dominates and the run takes hours. Seeds are fixed, and each artifact records package versions, model revisions and hardware.

Run that produced the tables:

<!-- BEGIN:runinfo -->
- Hardware: 12th Gen Intel(R) Core(TM) i5-12500H, 16 logical cores, 15.3 GB RAM; GPU NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)
- Python 3.12.16, torch 2.4.1, sentence-transformers 3.2.1
- Models: all-MiniLM-L6-v2 @ 1110a243, ms-marco-MiniLM-L-6-v2 @ 233902d2
- BEIR data revisions: SciFact b3b53356, seed 0
- Latency: 50 queries after 5 warm-up queries, 3 repeats, SciFact corpus (5183 documents), 12 torch threads
- Index build: BM25 0.4 s; MiniLM embeds 46 documents/s on CPU, 373/s on GPU
<!-- END:runinfo -->

## Limits

- The fit labels have no documented procedure. A single-author [preprint](https://www.researchsquare.com/article/rs-11697563) (not peer reviewed) relabelled 150 pairs blind and found weak agreement with them (κ = 0.32), and found that a model that never sees the job reaches an AUC of 0.73 against the labels. Treat them as a noisy reference, not ground truth.
- Pools are small (about 5 jobs per resume), so the benchmark tests ordering within a judged set, not search over a whole job board.
- MiniLM reads about 256 tokens and the cross-encoder 512, so long resumes are truncated; BM25 sees all of the text.
- The latency numbers come from one laptop. BM25 runs on the CPU in both latency runs, so its CPU and GPU rows should match; small gaps between them are run-to-run noise. An earlier run, made while other work was using the machine, showed BM25 at 30 ms on the GPU run against 14 ms on the CPU run, which is why the final run uses an idle machine.
- On a GPU the cross-encoder runs in half precision (fp16). On SciFact it ranks all 300 queries identically to full precision and runs about 3 times faster. Embeddings computed on a GPU are not bit-identical from run to run, which moved the NFCorpus dense mean by about 0.001 between two fresh runs; the intervals are an order of magnitude wider.

## Run the app

Pick a CV, and every job shows its rank after BM25, dense retrieval, fusion and the cross-encoder, so you can see which stage moved it. The Compare view puts the four methods side by side. The Evidence tab shows the tables above, read from the same artifacts.

![Ranked list with the rank trail for each job](docs/images/ui_rank.jpg)
![Four methods side by side](docs/images/ui_compare.jpg)

The corpus is 2,000 real postings sampled from [data_jobs](https://huggingface.co/datasets/lukebarousse/data_jobs) (Apache-2.0). That dataset has no description text, so a job is its title, company, location and extracted skills.

```bash
make bench-env                       # Python 3.12 environment with the models' dependencies
make serve                           # API on localhost:8000, first start downloads two ~90 MB models
cd frontend && npm install && npm run dev   # UI on localhost:3000
```

`docker compose -f infra/docker-compose.yml up --build` starts the same two services; I have not run the Docker build yet.

```bash
curl -X POST localhost:8000/rank -H 'Content-Type: application/json' \
  -d '{"cv_text":"Python FastAPI machine learning engineer, search and ranking","k":10}'
```

## Layout

| Path | Contents |
|---|---|
| `backend/app/` | API, ranking service, BM25, MiniLM embeddings, RRF fusion, cross-encoder |
| `bench/` | datasets, methods, bootstrap statistics, latency, CV–job study |
| `artifacts/` | benchmark outputs the README is generated from |
| `scripts/` | README generator, artifact gate, job sampler |
| `data/` | the 2,000-job sample and an example CV |
| `frontend/` | React UI |
