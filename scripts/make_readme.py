#!/usr/bin/env python3
"""Fill the generated sections of README.md from artifacts/*.json.

    python scripts/make_readme.py            # rewrite README.md
    python scripts/make_readme.py --check    # exit 1 if README.md differs (CI)

Text between <!-- BEGIN:name --> and <!-- END:name --> is generated. Everything else is hand-written
and contains no measured numbers.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ART = Path("artifacts")
BEIR = [("scifact", "SciFact"), ("nfcorpus", "NFCorpus")]
METHODS = [("bm25", "BM25"), ("dense", "MiniLM dense"), ("hybrid", "Hybrid (RRF)"), ("hybrid+ce", "Hybrid + cross-encoder")]


def load(name):
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else None


def ci(m, lo="lo", hi="hi"):
    return f"{m['mean']:.3f} [{m[lo]:.3f}, {m[hi]:.3f}]"


def diff(x):
    return f"{x['diff']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def beir_tables():
    data = {k: load(f"beir_{k}.json") for k, _ in BEIR}
    ref = json.loads(Path("bench/reference.json").read_text())["bm25_ndcg@10"]
    rows = []
    for m, label in METHODS:
        row = [label]
        for k, _ in BEIR:
            s = data[k]["summary"][m]["ndcg@10"]
            row.append(f"{s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]")
        rows.append(row)
    rows.append(["BM25, published (BEIR paper)"] + [f"{ref[k]:.3f}" for k, _ in BEIR])
    ref_ce = json.loads(Path("bench/reference.json").read_text())["bm25_plus_cross_encoder_ndcg@10"]
    rows.append(["BM25 + cross-encoder, published (BEIR paper; different first stage)"] + [f"{ref_ce[k]:.3f}" for k, _ in BEIR])
    head = ["nDCG@10 (95% CI)"] + [f"{n} ({data[k]['n_queries']} queries)" for k, n in BEIR]
    t1 = table(head, rows)
    pairs = [("hybrid-bm25", "Hybrid minus BM25"), ("hybrid-dense", "Hybrid minus dense"), ("dense-bm25", "Dense minus BM25"),
             ("hybrid+ce-hybrid", "Cross-encoder rerank minus hybrid")]
    rows = [[label] + [diff(data[k]["paired_differences"][p]["ndcg@10"]) for k, _ in BEIR] for p, label in pairs]
    t2 = table(["Paired difference in nDCG@10 (95% CI)"] + [n for _, n in BEIR], rows)
    return t1 + "\n\nPaired bootstrap over queries; an interval that excludes 0 is a real difference at this sample size.\n\n" + t2


def cvjob_tables():
    d = load("cvjob.json")
    dirs = [("resume_to_jobs", "Resume → jobs"), ("job_to_resumes", "Job → resumes")]
    names = [("random", "Random order")] + METHODS
    rows = []
    for m, label in names:
        rows.append([label] + [ci(d[k]["summary"][m]) for k, _ in dirs])
    head = ["nDCG@5 (95% CI)"] + [f"{n} ({d[k]['n_queries']} queries, pool ≈{d[k]['pool_size_mean']:.0f})" for k, n in dirs]
    t1 = table(head, rows)
    pairs = [("bm25-random", "BM25 minus random"), ("dense-random", "Dense minus random"), ("hybrid-bm25", "Hybrid minus BM25"),
             ("hybrid-dense", "Hybrid minus dense"), ("hybrid+ce-hybrid", "Cross-encoder rerank minus hybrid")]
    rows = [[label] + [diff(d[k]["paired_differences"][p]) for k, _ in dirs] for p, label in pairs]
    t2 = table(["Paired difference in nDCG@5 (95% CI)"] + [n for _, n in dirs], rows)
    return t1 + "\n\n" + t2


def latency_table():
    cpu, gpu = load("latency_scifact_cpu.json"), load("latency_scifact_cuda.json")
    names = [("bm25", "BM25"), ("dense", "Dense (embed query + dot product)"), ("hybrid", "Hybrid"),
             ("hybrid+ce@20", "Hybrid + cross-encoder, top 20"), ("hybrid+ce@100", "Hybrid + cross-encoder, top 100")]
    head = ["Per query, ms", "CPU p50", "CPU p95"] + (["GPU p50", "GPU p95"] if gpu else [])
    rows = []
    for k, label in names:
        row = [label, f"{cpu['pipelines'][k]['p50_ms']:.0f}", f"{cpu['pipelines'][k]['p95_ms']:.0f}"]
        if gpu:
            row += [f"{gpu['pipelines'][k]['p50_ms']:.0f}", f"{gpu['pipelines'][k]['p95_ms']:.0f}"]
        rows.append(row)
    return table(head, rows)


def run_info():
    a, c, g = load("beir_scifact.json"), load("latency_scifact_cpu.json"), load("latency_scifact_cuda.json")
    m = c["manifest"]
    hw = m["hardware"]
    lines = [
        f"- Hardware: {hw['cpu']}, {hw['logical_cores']} logical cores, {hw['ram_gb']} GB RAM"
        + (f"; GPU {g['manifest']['hardware']['gpu']} (4 GB)" if g and g["manifest"]["hardware"].get("gpu") else ""),
        f"- Python {m['python']}, torch {m['packages']['torch']}, sentence-transformers {m['packages']['sentence-transformers']}",
        f"- Models: all-MiniLM-L6-v2 @ {m['models']['embed'][:8]}, ms-marco-MiniLM-L-6-v2 @ {m['models']['cross_encoder'][:8]}",
        f"- BEIR data revisions: SciFact {a['revisions']['corpus'][:8]}, seed {m['seed']}",
        f"- Latency: {c['queries']} queries after {c['warmup_queries']} warm-up queries, {c['repeats']} repeats, SciFact corpus ({c['n_docs']} documents), {c['torch_threads']} torch threads",
        f"- Index build: BM25 {c['setup']['bm25_index_build_s']:.1f} s; MiniLM embeds {c['setup']['embed_docs_per_s']:.0f} documents/s on CPU"
        + (f", {g['setup']['embed_docs_per_s']:.0f}/s on GPU" if g else ""),
    ]
    return "\n".join(lines)


SECTIONS = {"beir": beir_tables, "cvjob": cvjob_tables, "latency": latency_table, "runinfo": run_info}


def render(text):
    for name, fn in SECTIONS.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->)\n.*?(<!-- END:{name} -->)", re.S)
        if not pat.search(text):
            sys.exit(f"README.md has no {name} markers")
        text = pat.sub(lambda m, fn=fn: m.group(1) + "\n" + fn() + "\n" + m.group(2), text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    path = Path("README.md")
    old = path.read_text(encoding="utf-8")
    new = render(old)
    if args.check:
        if new != old:
            sys.exit("README.md is out of date: run python scripts/make_readme.py")
        print("README.md matches artifacts")
        return
    path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
