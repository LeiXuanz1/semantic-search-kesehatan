import sys

from indexing import load_index
from preprocessing import preprocess
from snippet import load_documents, print_results
from tfidf_retrieval import build_tfidf_model, query_vector, vector_length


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


def cosine_similarity(qvec, dvec, q_length, d_length):
    dot = 0.0
    for term, q_weight in qvec.items():
        dot += q_weight * dvec.get(term, 0.0)
    if q_length == 0 or d_length == 0:
        return 0.0
    return dot / (q_length * d_length)


def rank_cosine(query, index, model, k=10):
    qvec = query_vector(query, model["idf"])
    if not qvec:
        return []
    q_length = vector_length(qvec)

    results = []
    for doc_id in get_candidates(index, qvec):
        score = cosine_similarity(qvec, model["doc_vectors"][doc_id], q_length,
                                  model["doc_lengths"][doc_id])
        results.append((doc_id, score))

    doc_order = list(index["doc_len"])
    results.sort(key=lambda item: (-item[1], doc_order.index(item[0])))
    if k is None:
        return results
    return results[:k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "obat untuk penyakit Parkinson"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    index = load_index()
    model = build_tfidf_model(index)
    docs = load_documents()

    known, unknown = split_query_terms(query, index)
    results = rank_cosine(query, index, model, k)
    print_results(query, known, unknown, results, len(get_candidates(index, known)),
                  docs, "TF-IDF + cosine")


if __name__ == "__main__":
    main()