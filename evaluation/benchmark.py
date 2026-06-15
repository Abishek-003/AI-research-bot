import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import json
import csv
import statistics
from datetime import datetime
from app.pipeline import ResearchRAG

rag = ResearchRAG()

with open("evaluation/ground_truth.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

results = []
start_total = time.time()

for item in dataset:
    question = item["question"]

    t0 = time.time()
    answer = rag.ask(question)["answer"]
    latency = round(time.time() - t0, 4)

    results.append({
        "question": question,
        "answer": answer,
        "latency_seconds": latency
    })

elapsed = round(time.time() - start_total, 2)
timestamp = datetime.now().isoformat()
latencies = [r["latency_seconds"] for r in results]
latencies_sorted = sorted(latencies)
n = len(latencies_sorted)

stats = {
    "timestamp": timestamp,
    "questions": len(dataset),
    "total_time_seconds": elapsed,
    "avg_latency": round(statistics.mean(latencies), 4),
    "median_latency": round(statistics.median(latencies), 4),
    "p90_latency": round(latencies_sorted[int(0.90 * n)], 4),
    "p95_latency": round(latencies_sorted[int(0.95 * n)], 4),
    "min_latency": round(min(latencies), 4),
    "max_latency": round(max(latencies), 4),
    "throughput_qps": round(len(dataset) / elapsed, 4)
}

# JSON
output = {**stats, "results": results}
with open("benchmark_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4)

# CSV
with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["question", "answer", "latency_seconds"])
    writer.writeheader()
    writer.writerows(results)

# TXT
with open("benchmark_results.txt", "w", encoding="utf-8") as f:
    f.write("=" * 50 + "\n")
    f.write("BENCHMARK\n")
    f.write("=" * 50 + "\n")
    f.write(f"Timestamp:        {timestamp}\n")
    f.write(f"Questions:        {stats['questions']}\n")
    f.write(f"Total Time:       {elapsed} seconds\n")
    f.write("-" * 50 + "\n")
    f.write(f"Avg Latency:      {stats['avg_latency']:.4f} s\n")
    f.write(f"Median Latency:   {stats['median_latency']:.4f} s\n")
    f.write(f"P90 Latency:      {stats['p90_latency']:.4f} s\n")
    f.write(f"P95 Latency:      {stats['p95_latency']:.4f} s\n")
    f.write(f"Min Latency:      {stats['min_latency']:.4f} s\n")
    f.write(f"Max Latency:      {stats['max_latency']:.4f} s\n")
    f.write(f"Throughput:       {stats['throughput_qps']:.4f} q/s\n")