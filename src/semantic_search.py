import sys

import numpy as np
import pandas as pd

from chunking import CHUNKS_PATH
from embedding import CHUNK_VECTORS_PATH, encode_queries, load_model
from snippet import load_documents


def load_semantic_index():
    chunks = pd.read_csv(CHUNKS_PATH)
    vectors = np.load(CHUNK_VECTORS_PATH)
    if len(chunks) != len(vectors):
        raise ValueError("Jumlah potongan dan embedding berbeda. Jalankan ulang src/embedding.py.")
    return {"doc_ids": list(chunks["doc_id"]), "texts": list(chunks["text"]), "vectors": vectors}


def rank_semantic(query_vector, semantic_index, k=10):
    # semua vektor panjangnya 1, jadi perkalian titik = cosine similarity
    scores = semantic_index["vectors"] @ query_vector

    # skor dokumen = skor potongannya yang paling mirip dengan query
    best = {}
    for doc_id, text, score in zip(semantic_index["doc_ids"], semantic_index["texts"], scores):
        if doc_id not in best or score > best[doc_id][0]:
            best[doc_id] = (float(score), text)

    results = [(doc_id, score, text) for doc_id, (score, text) in best.items()]
    results.sort(key=lambda item: -item[1])
    if k is None:
        return results
    return results[:k]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "wajah tiba-tiba lumpuh sebelah"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    docs = load_documents()
    semantic_index = load_semantic_index()
    query_vector = encode_queries(load_model(), [query])[0]

    print(f'\nQuery: "{query}" | Top-{k} Semantic Search\n')
    for rank, (doc_id, score, text) in enumerate(rank_semantic(query_vector, semantic_index, k), start=1):
        print(f"{rank:>2}. [{score:.4f}] {docs[doc_id]['title']}  ({doc_id}, {docs[doc_id]['topic_category']})")
        print("    " + text[:250] + " ...")


if __name__ == "__main__":
    main()
