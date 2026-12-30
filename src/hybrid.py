import sys

from bm25 import rank_bm25
from embedding import encode_queries, load_model
from indexing import load_index
from semantic_search import load_semantic_index, rank_semantic
from snippet import load_documents

RRF_K = 60


def reciprocal_rank_fusion(rankings, rrf_k=RRF_K):
    # RRF(d) = jumlah 1 / (k + peringkat d) dari setiap metode yang menemukan d
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def rank_hybrid(query, query_vector, index, semantic_index, k=10):
    bm25_ids = [doc_id for doc_id, _ in rank_bm25(query, index, k=None)]
    semantic_ids = [doc_id for doc_id, _, _ in rank_semantic(query_vector, semantic_index, k=None)]
    results = reciprocal_rank_fusion([bm25_ids, semantic_ids])
    if k is None:
        return results
    return results[:k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "wajah tiba-tiba lumpuh sebelah"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    docs = load_documents()
    index = load_index()
    semantic_index = load_semantic_index()
    query_vector = encode_queries(load_model(), [query])[0]

    bm25_ids = [doc_id for doc_id, _ in rank_bm25(query, index, k=None)]
    semantic_ids = [doc_id for doc_id, _, _ in rank_semantic(query_vector, semantic_index, k=None)]

    print(f'\nQuery: "{query}" | Top-{k} Hybrid (RRF, k={RRF_K})\n')
    for rank, (doc_id, score) in enumerate(rank_hybrid(query, query_vector, index, semantic_index, k), start=1):
        bm25_rank = bm25_ids.index(doc_id) + 1 if doc_id in bm25_ids else "-"
        semantic_rank = semantic_ids.index(doc_id) + 1
        print(f"{rank:>2}. [{score:.4f}] {docs[doc_id]['title']}  ({doc_id})"
              f"  | BM25 #{bm25_rank}, Semantic #{semantic_rank}")


if __name__ == "__main__":
    main()
