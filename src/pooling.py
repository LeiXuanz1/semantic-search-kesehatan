from pathlib import Path

import numpy as np
import pandas as pd

from bm25 import rank_bm25
from cosine_ranking import rank_cosine
from embedding import QUERIES_PATH, QUERY_VECTORS_PATH
from hybrid import rank_hybrid
from indexing import load_index
from semantic_search import load_semantic_index, rank_semantic
from snippet import load_documents
from tfidf_retrieval import build_tfidf_model

ROOT = Path(__file__).resolve().parent.parent
OLD_QRELS_PATH = ROOT / "evaluation" / "qrels_tugas2.csv"
POOL_PATH = ROOT / "evaluation" / "pool.csv"
POOL_DEPTH = 10


def main():
    docs = load_documents()
    index = load_index()
    tfidf_model = build_tfidf_model(index)
    semantic_index = load_semantic_index()
    queries = pd.read_csv(QUERIES_PATH)
    query_vectors = np.load(QUERY_VECTORS_PATH)
    old_qrels = pd.read_csv(OLD_QRELS_PATH)
    doc_order = list(index["doc_len"])

    rows = []
    for (_, row), vector in zip(queries.iterrows(), query_vectors):
        rankings = [
            rank_cosine(row["query"], index, tfidf_model, POOL_DEPTH),
            rank_bm25(row["query"], index, POOL_DEPTH),
            rank_semantic(vector, semantic_index, POOL_DEPTH),
            rank_hybrid(row["query"], vector, index, semantic_index, POOL_DEPTH),
        ]
        candidates = set(old_qrels.loc[old_qrels["query_id"] == row["query_id"], "doc_id"])
        for ranking in rankings:
            candidates.update(result[0] for result in ranking)

        # diurutkan menurut doc_id agar penilai tidak tahu metode mana yang menemukannya
        for doc_id in sorted(candidates, key=doc_order.index):
            rows.append({"query_id": row["query_id"], "query": row["query"],
                         "kebutuhan_informasi": row["kebutuhan_informasi"],
                         "doc_id": doc_id, "title": docs[doc_id]["title"], "url": docs[doc_id]["url"]})

    pool = pd.DataFrame(rows)
    pool.to_csv(POOL_PATH, index=False)
    print("Pasangan query-dokumen yang perlu dinilai:", len(pool))
    print("Rata-rata per query:", round(len(pool) / len(queries), 1))


if __name__ == "__main__":
    main()
