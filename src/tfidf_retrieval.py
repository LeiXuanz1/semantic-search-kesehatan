import math
import sys

from indexing import load_index
from preprocessing import preprocess


def tf_weight(tf):
    if tf > 0:
        return 1 + math.log10(tf)
    return 0.0


def compute_idf(index):
    N = index["N"]
    idf = {}
    for term, df in index["df"].items():
        idf[term] = math.log10(N / df)
    return idf


def vector_length(vector):
    return math.sqrt(sum(weight * weight for weight in vector.values()))


def build_doc_vectors(index, idf):
    doc_vectors = {doc_id: {} for doc_id in index["doc_len"]}
    for term, postings in index["postings"].items():
        for doc_id, tf in postings.items():
            doc_vectors[doc_id][term] = tf_weight(tf) * idf[term]
    return doc_vectors


def build_tfidf_model(index):
    idf = compute_idf(index)
    doc_vectors = build_doc_vectors(index, idf)
    doc_lengths = {doc_id: vector_length(vec) for doc_id, vec in doc_vectors.items()}
    return {"idf": idf, "doc_vectors": doc_vectors, "doc_lengths": doc_lengths}


def query_vector(query, idf):
    tf_query = {}
    for term in preprocess(query):
        if term in idf:
            tf_query[term] = tf_query.get(term, 0) + 1

    vector = {}
    for term, tf in tf_query.items():
        vector[term] = tf_weight(tf) * idf[term]
    return vector


def main():
    index = load_index()
    model = build_tfidf_model(index)
    query = sys.argv[1] if len(sys.argv) > 1 else "obat untuk penyakit Parkinson"

    qvec = query_vector(query, model["idf"])
    print("Query:", query)
    print("Term :", preprocess(query))
    for term, weight in qvec.items():
        print(f"  {term:<12} df={index['df'][term]:<4} idf={model['idf'][term]:.4f}  bobot={weight:.4f}")
    print("Panjang vektor query:", round(vector_length(qvec), 4))


if __name__ == "__main__":
    main()