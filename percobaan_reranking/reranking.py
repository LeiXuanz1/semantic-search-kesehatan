import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder

from embedding import QUERIES_PATH, QUERY_VECTORS_PATH, encode_queries, load_model
from hybrid import rank_hybrid
from indexing import load_index
from semantic_search import load_semantic_index, rank_semantic
from snippet import load_documents

ROOT = Path(__file__).resolve().parent.parent
RERANK_PATH = ROOT / "evaluation" / "rerank_scores.csv"
RERANK_INFO_PATH = ROOT / "evaluation" / "rerank_info.json"

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
N_CANDIDATES = 20


def load_reranker():
    return CrossEncoder(RERANK_MODEL, max_length=512)


def rank_rerank(query, query_vector, index, semantic_index, docs, reranker, k=10):
    hybrid_ids = [doc_id for doc_id, _ in rank_hybrid(query, query_vector, index, semantic_index, k=None)]
    passages = {doc_id: text for doc_id, _, text in rank_semantic(query_vector, semantic_index, k=None)}

    candidates = hybrid_ids[:N_CANDIDATES]
    pairs = [(query, docs[doc_id]["title"] + ". " + passages[doc_id]) for doc_id in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)

    results = [(doc_id, float(score)) for doc_id, score in zip(candidates, scores)]
    results.sort(key=lambda item: -item[1])
    return results[:k]


def main():
    docs = load_documents()
    index = load_index()
    semantic_index = load_semantic_index()
    reranker = load_reranker()

    if len(sys.argv) > 1:
        query = sys.argv[1]
        query_vector = encode_queries(load_model(), [query])[0]
        for rank, (doc_id, score) in enumerate(
                rank_rerank(query, query_vector, index, semantic_index, docs, reranker, k=5), start=1):
            print(f"{rank}. [{score:.4f}] {docs[doc_id]['title']} ({doc_id})")
        return

    queries = pd.read_csv(QUERIES_PATH)
    query_vectors = np.load(QUERY_VECTORS_PATH)
    rows = []
    start = time.time()
    for (_, row), vector in zip(queries.iterrows(), query_vectors):
        results = rank_rerank(row["query"], vector, index, semantic_index, docs, reranker, k=N_CANDIDATES)
        for rank, (doc_id, score) in enumerate(results, start=1):
            rows.append({"query_id": row["query_id"], "peringkat": rank, "doc_id": doc_id, "skor": score})
        print(f"{row['query_id']:<4} {row['query'][:50]:<50} selesai")
    seconds = time.time() - start

    pd.DataFrame(rows).to_csv(RERANK_PATH, index=False)
    info = {"model": RERANK_MODEL, "kandidat": N_CANDIDATES, "detik_per_query": round(seconds / len(queries), 2),
            "sentence-transformers": version("sentence-transformers")}
    RERANK_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\n{len(queries)} query selesai, rata-rata {seconds / len(queries):.1f} detik per query")
    print("Tersimpan: evaluation/rerank_scores.csv")


if __name__ == "__main__":
    main()
