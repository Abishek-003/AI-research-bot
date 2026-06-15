import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import csv
import statistics
from datetime import datetime

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)

from app.pipeline import ResearchRAG

rag = ResearchRAG()

os.makedirs("evaluation_results", exist_ok=True)

with open("evaluation/ground_truth.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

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

# ── DeepEval Metrics ──────────────────────────────────────────
answer_relevancy_metric = AnswerRelevancyMetric(
    threshold=0.7,
    include_reason=True
)

faithfulness_metric = FaithfulnessMetric(
    threshold=0.7,
    include_reason=True
)

contextual_precision_metric = ContextualPrecisionMetric(
    threshold=0.7,
    include_reason=True
)

contextual_recall_metric = ContextualRecallMetric(
    threshold=0.7,
    include_reason=True
)

contextual_relevancy_metric = ContextualRelevancyMetric(
    threshold=0.7,
    include_reason=True
)

deepeval_results = []
aggregate_scores = {
    "answer_relevancy": [],
    "faithfulness": [],
    "contextual_precision": [],
    "contextual_recall": [],
    "contextual_relevancy": []
}

for sample in samples:
    test_case = LLMTestCase(
        input=sample["question"],
        actual_output=sample["answer"],
        expected_output=sample["ground_truth"],
        retrieval_context=sample["contexts"]
    )

    answer_relevancy_metric.measure(test_case)
    faithfulness_metric.measure(test_case)
    contextual_precision_metric.measure(test_case)
    contextual_recall_metric.measure(test_case)
    contextual_relevancy_metric.measure(test_case)

    row = {
        "question": sample["question"],
        "ground_truth": sample["ground_truth"],
        "answer": sample["answer"],

        "answer_relevancy": round(answer_relevancy_metric.score, 4),
        "answer_relevancy_reason": answer_relevancy_metric.reason,

        "faithfulness": round(faithfulness_metric.score, 4),
        "faithfulness_reason": faithfulness_metric.reason,

        "contextual_precision": round(contextual_precision_metric.score, 4),
        "contextual_precision_reason": contextual_precision_metric.reason,

        "contextual_recall": round(contextual_recall_metric.score, 4),
        "contextual_recall_reason": contextual_recall_metric.reason,

        "contextual_relevancy": round(contextual_relevancy_metric.score, 4),
        "contextual_relevancy_reason": contextual_relevancy_metric.reason,
    }

    deepeval_results.append(row)

    aggregate_scores["answer_relevancy"].append(answer_relevancy_metric.score)
    aggregate_scores["faithfulness"].append(faithfulness_metric.score)
    aggregate_scores["contextual_precision"].append(contextual_precision_metric.score)
    aggregate_scores["contextual_recall"].append(contextual_recall_metric.score)
    aggregate_scores["contextual_relevancy"].append(contextual_relevancy_metric.score)

metric_names = [
    "answer_relevancy",
    "faithfulness",
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy"
]

deep_scores = {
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

composite_score = round(sum(deep_scores.values()) / len(deep_scores), 4)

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
    "deepeval": {
        "metrics": deep_scores,
        "composite_score": composite_score,
        "failure_rates": failure_rates
    }
}

with open("evaluation_results/combined_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

# ── Save DeepEval CSV (per-sample) ────────────────────────────
with open("evaluation_results/deepeval_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(deepeval_results[0].keys()))
    writer.writeheader()
    writer.writerows(deepeval_results)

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

    f.write("\n--- DEEPEVAL METRICS ---\n")
    f.write(f"Composite Score:   {composite_score:.4f}\n")
    for metric, score in deep_scores.items():
        f.write(f"{metric:<25} {score:.4f}\n")

    f.write("\n--- FAILURE RATES (score < 0.5) ---\n")
    for metric, rate in failure_rates.items():
        f.write(f"{metric:<25} {rate:.4f}\n")

print("Evaluation complete. Results saved to evaluation_results/")