import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from datetime import datetime
from app.pipeline import ResearchRAG

rag = ResearchRAG()

with open("evaluation/ground_truth.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

total = len(dataset)
hits = 0
hit_at_1 = 0
hit_at_3 = 0
hit_at_5 = 0

for item in dataset:
    question = item["question"]
    paper = item["paper"]

    docs = rag.retriever.invoke(question)
    sources = [doc.metadata.get("source", "") for doc in docs]

    if any(paper.lower() in s.lower() for s in sources):
        hits += 1
    if any(paper.lower() in s.lower() for s in sources[:1]):
        hit_at_1 += 1
    if any(paper.lower() in s.lower() for s in sources[:3]):
        hit_at_3 += 1
    if any(paper.lower() in s.lower() for s in sources[:5]):
        hit_at_5 += 1

results = {
    "timestamp": datetime.now().isoformat(),
    "total": total,
    "hits": hits,
    "recall": round(hits / total, 4),
    "hit_at_1": round(hit_at_1 / total, 4),
    "hit_at_3": round(hit_at_3 / total, 4),
    "hit_at_5": round(hit_at_5 / total, 4),
    "miss_rate": round(1 - (hits / total), 4)
}

with open("retrieval_recall_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

with open("retrieval_recall_results.txt", "w", encoding="utf-8") as f:
    f.write("=" * 50 + "\n")
    f.write("RETRIEVAL RECALL\n")
    f.write("=" * 50 + "\n")
    f.write(f"Timestamp:   {results['timestamp']}\n")
    f.write(f"Total:       {total}\n")
    f.write(f"Hits:        {hits}\n")
    f.write("-" * 50 + "\n")
    f.write(f"Recall:      {results['recall']:.4f}\n")
    f.write(f"Hit@1:       {results['hit_at_1']:.4f}\n")
    f.write(f"Hit@3:       {results['hit_at_3']:.4f}\n")
    f.write(f"Hit@5:       {results['hit_at_5']:.4f}\n")
    f.write(f"Miss Rate:   {results['miss_rate']:.4f}\n")