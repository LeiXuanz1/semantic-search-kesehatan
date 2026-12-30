from pathlib import Path

import numpy as np
import pandas as pd

from bm25 import rank_bm25
from cosine_ranking import rank_cosine
from embedding import QUERIES_PATH, QUERY_VECTORS_PATH
from hybrid import rank_hybrid
from indexing import load_index
from semantic_search import load_semantic_index, rank_semantic
from tfidf_retrieval import build_tfidf_model

ROOT = Path(__file__).resolve().parent.parent
JUDGMENTS_PATH = ROOT / "evaluation" / "penilaian.csv"
RESULTS_PATH = ROOT / "evaluation" / "results.csv"
SUMMARY_PATH = ROOT / "evaluation" / "summary.csv"

K = 5
METHODS = ["TF-IDF + cosine", "BM25", "Semantic", "Hybrid"]
METRICS = [f"P@{K}", f"R@{K}", "RR", "AP"]


def precision_at_k(ranked_ids, relevant, k):
    return len(set(ranked_ids[:k]) & relevant) / k


def recall_at_k(ranked_ids, relevant, k):
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked_ids, relevant):
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def average_precision(ranked_ids, relevant):
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def load_ground_truth():
    judgments = pd.read_csv(JUDGMENTS_PATH, encoding="utf-8-sig")
    relevant = judgments[judgments["relevan"] == 1]
    return relevant.groupby("query_id")["doc_id"].apply(set).to_dict()


def run_all_methods(query, query_vector, index, tfidf_model, semantic_index):
    results = {
        "TF-IDF + cosine": rank_cosine(query, index, tfidf_model, k=None),
        "BM25": rank_bm25(query, index, k=None),
        "Semantic": rank_semantic(query_vector, semantic_index, k=None),
        "Hybrid": rank_hybrid(query, query_vector, index, semantic_index, k=None),
    }
    return {method: [item[0] for item in ranking] for method, ranking in results.items()}


def evaluate():
    index = load_index()
    tfidf_model = build_tfidf_model(index)
    semantic_index = load_semantic_index()
    queries = pd.read_csv(QUERIES_PATH)
    query_vectors = np.load(QUERY_VECTORS_PATH)
    ground_truth = load_ground_truth()

    rows = []
    for (_, row), vector in zip(queries.iterrows(), query_vectors):
        relevant = ground_truth[row["query_id"]]
        rankings = run_all_methods(row["query"], vector, index, tfidf_model, semantic_index)
        for method, ranked_ids in rankings.items():
            rows.append({
                "query_id": row["query_id"], "query": row["query"], "tipe": row["tipe"],
                "jumlah_relevan": len(relevant), "metode": method,
                f"P@{K}": precision_at_k(ranked_ids, relevant, K),
                f"R@{K}": recall_at_k(ranked_ids, relevant, K),
                "RR": reciprocal_rank(ranked_ids, relevant),
                "AP": average_precision(ranked_ids, relevant),
            })
    return pd.DataFrame(rows)


def summarize(results):
    # rata-rata RR = MRR, rata-rata AP = MAP
    per_type = results.groupby(["tipe", "metode"])[METRICS].mean()
    tables = {tipe: per_type.loc[tipe] for tipe in ["pendek-spesifik", "umum", "pertanyaan"]}
    tables["rata-rata 3 tipe"] = per_type.groupby("metode").mean()
    tables["semua query"] = results.groupby("metode")[METRICS].mean()

    summary = pd.concat(tables, names=["kelompok", "metode"])
    summary = summary.rename(columns={"RR": "MRR", "AP": "MAP"})
    order = [(group, method) for group in tables for method in METHODS]
    return summary.loc[order].round(3)


def main():
    results = evaluate()
    summary = summarize(results)
    results.round(4).to_csv(RESULTS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH)
    print(summary.to_string())
    print("\nTersimpan: evaluation/results.csv dan evaluation/summary.csv")


if __name__ == "__main__":
    main()
