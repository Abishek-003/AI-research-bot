import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from datetime import datetime
from app.pipeline import ResearchRAG

rag = ResearchRAG()

with open("evaluation/ground_truth.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

vector_hits = 0
rerank_hits = 0
vector_mrr = 0.0
rerank_mrr = 0.0

def reciprocal_rank(paper, sources):
    for i, s in enumerate(sources):
        if paper.lower() in s.lower():
            return 1 / (i + 1)
    return 0.0

for item in dataset:
    question = item["question"]
    paper = item["paper"]

    docs = rag.retriever.invoke(question)

    sources = [d.metadata.get("source", "") for d in docs[:5]]
    if any(paper.lower() in s.lower() for s in sources):
        vector_hits += 1
    vector_mrr += reciprocal_rank(paper, sources)

    reranked = rag.reranker.rerank(question, docs, top_k=5)
    rerank_sources = [d.metadata.get("source", "") for d in reranked]
    if any(paper.lower() in s.lower() for s in rerank_sources):
        rerank_hits += 1
    rerank_mrr += reciprocal_rank(paper, rerank_sources)

total = len(dataset)

results = {
    "timestamp": datetime.now().isoformat(),
    "total": total,
    "vector_hits": vector_hits,
    "reranker_hits": rerank_hits,
    "vector_recall": round(vector_hits / total, 4),
    "reranker_recall": round(rerank_hits / total, 4),
    "rerank_delta": round((rerank_hits - vector_hits) / total, 4),
    "vector_mrr": round(vector_mrr / total, 4),
    "reranker_mrr": round(rerank_mrr / total, 4)
}

with open("reranker_eval_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

with open("reranker_eval_results.txt", "w", encoding="utf-8") as f:
    f.write("=" * 50 + "\n")
    f.write("RERANKER EVALUATION\n")
    f.write("=" * 50 + "\n")
    f.write(f"Timestamp:        {results['timestamp']}\n")
    f.write(f"Total:            {total}\n")
    f.write("-" * 50 + "\n")
    f.write(f"Vector Recall:    {results['vector_recall']:.4f}\n")
    f.write(f"Reranker Recall:  {results['reranker_recall']:.4f}\n")
    f.write(f"Rerank Delta:     {results['rerank_delta']:+.4f}\n")
    f.write("-" * 50 + "\n")
    f.write(f"Vector MRR:       {results['vector_mrr']:.4f}\n")
    f.write(f"Reranker MRR:     {results['reranker_mrr']:.4f}\n")