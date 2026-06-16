import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import csv
import statistics
from datetime import datetime

from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util

from app.pipeline import ResearchRAG

rag = ResearchRAG()

os.makedirs("evaluation_results", exist_ok=True)

with open("evaluation/ground_truth.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# Local evaluation models (no API)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

samples = []
benchmark_results = []
start_total = time.time()

for item in dataset:
    question = item["question"]
    gt = item["ground_truth"]

    docs = rag.retriever.invoke(question)
    contexts = [d.page_content for d in docs]

    t0 = time.time()
    answer = rag.ask(question)["answer"]
    latency = round(time.time() - t0, 4)

    samples.append({
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": gt
    })

    benchmark_results.append({
        "question": question,
        "answer": answer,
        "latency_seconds": latency
    })

elapsed = round(time.time() - start_total, 2)
timestamp = datetime.now().isoformat()

# ── Local Eval Metrics ────────────────────────────────────────
def cosine_sim(a: str, b: str) -> float:
    emb1 = embed_model.encode(a, convert_to_tensor=True)
    emb2 = embed_model.encode(b, convert_to_tensor=True)
    return round(float(util.cos_sim(emb1, emb2)[0][0]), 4)

def rouge_scores(answer: str, gt: str):
    scores = rouge.score(gt, answer)
    return round(scores["rouge1"].fmeasure, 4), round(scores["rougeL"].fmeasure, 4)

def context_similarity(answer: str, contexts: list[str]) -> float:
    joined = " ".join(contexts) if contexts else ""
    if not joined.strip():
        return 0.0
    return cosine_sim(answer, joined)

def gt_context_similarity(gt: str, contexts: list[str]) -> float:
    joined = " ".join(contexts) if contexts else ""
    if not joined.strip():
        return 0.0
    return cosine_sim(gt, joined)

eval_results = []
aggregate_scores = {
    "semantic_similarity": [],
    "rouge1_f1": [],
    "rougeL_f1": [],
    "answer_context_similarity": [],
    "groundtruth_context_similarity": []
}

for sample in samples:
    answer = sample["answer"]
    gt = sample["ground_truth"]
    contexts = sample["contexts"]

    semantic_similarity = cosine_sim(answer, gt)
    rouge1_f1, rougeL_f1 = rouge_scores(answer, gt)
    answer_context_sim = context_similarity(answer, contexts)
    gt_context_sim = gt_context_similarity(gt, contexts)

    row = {
        "question": sample["question"],
        "ground_truth": gt,
        "answer": answer,
        "semantic_similarity": semantic_similarity,
        "rouge1_f1": rouge1_f1,
        "rougeL_f1": rougeL_f1,
        "answer_context_similarity": answer_context_sim,
        "groundtruth_context_similarity": gt_context_sim
    }

    eval_results.append(row)

    aggregate_scores["semantic_similarity"].append(semantic_similarity)
    aggregate_scores["rouge1_f1"].append(rouge1_f1)
    aggregate_scores["rougeL_f1"].append(rougeL_f1)
    aggregate_scores["answer_context_similarity"].append(answer_context_sim)
    aggregate_scores["groundtruth_context_similarity"].append(gt_context_sim)

metric_names = list(aggregate_scores.keys())

local_scores = {
    metric: round(sum(aggregate_scores[metric]) / len(aggregate_scores[metric]), 4)
    for metric in metric_names
}

threshold = 0.5
failure_rates = {
    metric: round(
        sum(1 for s in aggregate_scores[metric] if s < threshold) / len(aggregate_scores[metric]),
        4
    )
    for metric in metric_names
}

composite_score = round(sum(local_scores.values()) / len(local_scores), 4)

# ── Benchmark Stats ───────────────────────────────────────────
latencies = [r["latency_seconds"] for r in benchmark_results]
latencies_sorted = sorted(latencies)
n = len(latencies_sorted)

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    idx = min(max(int(p * len(sorted_vals)) - 1, 0), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 4)

bench_stats = {
    "total_time_seconds": elapsed,
    "avg_latency": round(statistics.mean(latencies), 4),
    "median_latency": round(statistics.median(latencies), 4),
    "p90_latency": percentile(latencies_sorted, 0.90),
    "p95_latency": percentile(latencies_sorted, 0.95),
    "min_latency": round(min(latencies), 4),
    "max_latency": round(max(latencies), 4),
    "throughput_qps": round(n / elapsed, 4) if elapsed > 0 else 0.0
}

# ── Save JSON ─────────────────────────────────────────────────
output = {
    "timestamp": timestamp,
    "total_samples": len(dataset),
    "benchmark": bench_stats,
    "local_eval": {
        "metrics": local_scores,
        "composite_score": composite_score,
        "failure_rates": failure_rates
    }
}

with open("evaluation_results/combined_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

# ── Save Local Eval CSV (per-sample) ──────────────────────────
with open("evaluation_results/local_eval_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(eval_results[0].keys()))
    writer.writeheader()
    writer.writerows(eval_results)

# ── Save Benchmark CSV (per-question latency) ─────────────────
with open("evaluation_results/benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["question", "answer", "latency_seconds"])
    writer.writeheader()
    writer.writerows(benchmark_results)

# ── Save TXT Summary ──────────────────────────────────────────
with open("evaluation_results/combined_results.txt", "w", encoding="utf-8") as f:
    f.write("=" * 50 + "\n")
    f.write("COMBINED EVALUATION RESULTS\n")
    f.write("=" * 50 + "\n")
    f.write(f"Timestamp:         {timestamp}\n")
    f.write(f"Total Samples:     {len(dataset)}\n")

    f.write("\n--- BENCHMARK ---\n")
    f.write(f"Total Time:        {elapsed} seconds\n")
    f.write(f"Avg Latency:       {bench_stats['avg_latency']:.4f} s\n")
    f.write(f"Median Latency:    {bench_stats['median_latency']:.4f} s\n")
    f.write(f"P90 Latency:       {bench_stats['p90_latency']:.4f} s\n")
    f.write(f"P95 Latency:       {bench_stats['p95_latency']:.4f} s\n")
    f.write(f"Min Latency:       {bench_stats['min_latency']:.4f} s\n")
    f.write(f"Max Latency:       {bench_stats['max_latency']:.4f} s\n")
    f.write(f"Throughput:        {bench_stats['throughput_qps']:.4f} q/s\n")

    f.write("\n--- LOCAL EVAL METRICS ---\n")
    f.write(f"Composite Score:   {composite_score:.4f}\n")
    for metric, score in local_scores.items():
        f.write(f"{metric:<30} {score:.4f}\n")

    f.write("\n--- FAILURE RATES (score < 0.5) ---\n")
    for metric, rate in failure_rates.items():
        f.write(f"{metric:<30} {rate:.4f}\n")

print("Evaluation complete. Results saved to evaluation_results/")