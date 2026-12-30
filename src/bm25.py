import math
import sys

from indexing import load_index
from preprocessing import preprocess
from snippet import load_documents, print_results

K1 = 1.2
B = 0.75


def bm25_idf(df, N):
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def bm25_tf_part(tf, doc_len, avgdl, k1=K1, b=B):
    if tf == 0:
        return 0.0
    length_norm = 1 - b + b * doc_len / avgdl
    return tf * (k1 + 1) / (tf + k1 * length_norm)


def split_query_terms(query, index):
    known, unknown = [], []
    for term in preprocess(query):
        if term in known or term in unknown:
            continue
        if term in index["df"]:
            known.append(term)
        else:
            unknown.append(term)
    return known, unknown


def get_candidates(index, query_terms):
    candidates = set()
    for term in query_terms:
        candidates.update(index["postings"][term].keys())
    return candidates


def bm25_score(query_terms, doc_id, index, k1=K1, b=B):
    score = 0.0
    for term in query_terms:
        tf = index["postings"][term].get(doc_id, 0)
        idf = bm25_idf(index["df"][term], index["N"])
        score += idf * bm25_tf_part(tf, index["doc_len"][doc_id], index["avgdl"], k1, b)
    return score


def rank_bm25(query, index, k=10, k1=K1, b=B):
    query_terms, _ = split_query_terms(query, index)
    if not query_terms:
        return []

    results = []
    for doc_id in get_candidates(index, query_terms):
        results.append((doc_id, bm25_score(query_terms, doc_id, index, k1, b)))

    doc_order = list(index["doc_len"])
    results.sort(key=lambda item: (-item[1], doc_order.index(item[0])))
    if k is None:
        return results
    return results[:k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "gejala demam berdarah"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    index = load_index()
    docs = load_documents()
    known, unknown = split_query_terms(query, index)
    results = rank_bm25(query, index, k)
    print_results(query, known, unknown, results, len(get_candidates(index, known)),
                  docs, f"BM25, k1={K1}, b={B}")


if __name__ == "__main__":
    main()