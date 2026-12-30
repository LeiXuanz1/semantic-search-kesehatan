import json
import re
from difflib import get_close_matches

import numpy as np
import pandas as pd

from bm25 import rank_bm25, split_query_terms
from embedding import QUERY_VECTORS_PATH, QUERIES_PATH, encode_queries
from evaluation import JUDGMENTS_PATH, K, METHODS, RESULTS_PATH, SUMMARY_PATH, run_all_methods
from hybrid import RRF_K, reciprocal_rank_fusion
from preprocessing import preprocess
from semantic_search import rank_semantic
from snippet import RE_SENTENCE_END, make_snippet
from tfidf_retrieval import build_tfidf_model

SEARCH_METHODS = ["bm25", "semantic", "hybrid"]
RESULT_COLUMNS = {"MAP": "AP", "MRR": "RR", f"P@{K}": f"P@{K}", f"R@{K}": f"R@{K}"}
METRICS = ["MAP", "MRR", f"P@{K}", f"R@{K}"]
EXAMPLE_IDS = ["Q18", "Q14", "Q16"]

# penyebab perbedaan hasil: query, artikel yang diamati, penjelasan
CAUSES = [
    ("Q18", "Obesitas anak",
     'Artikel ini memakai kata "obesitas" dan tidak memuat kata "gemuk", jadi BM25 kehilangan kata yang '
     'nilainya paling besar. BM25 menaikkan Busung lapar karena memuat "gemuk" dan "anak". '
     'Semantic tetap menemukan artikel ini walaupun katanya berbeda.'),
    ("Q14", "Sindrom Ramsay Hunt",
     'Kata "wajah" dan "lumpuh" tertulis di artikel ini, jadi BM25 langsung menemukannya. Semantic menaruh '
     'Biang keringat di urutan pertama, padahal artikel itu tidak memuat kata "lumpuh". Selisih skor '
     'keduanya hanya 0,010, sehingga urutannya mudah tertukar.'),
    ("Q16", "Gangguan afektif musiman",
     'Ketiga artikel relevan tidak memuat kata "sedih". BM25 menaruh Penyakit degeneratif saraf di urutan '
     'pertama karena memuat "sedih" dan "terus". Semantic menaruh ketiga artikel relevan di urutan 1 sampai 3.'),
]


def rank_everything(engine, query):
    # model hanya dipanggil sekali per pertanyaan, hasilnya dipakai oleh semua metode
    query_terms, unknown_terms = split_query_terms(query, engine["index"])
    bm25 = rank_bm25(query, engine["index"], k=None)
    data = {"query": query, "query_terms": query_terms, "unknown_terms": unknown_terms, "ranking": {"bm25": bm25}}

    if engine["model"] is not None:
        data["query_vector"] = encode_queries(engine["model"], [query])[0]
        semantic = rank_semantic(data["query_vector"], engine["semantic_index"], k=None)
        data["passages"] = {doc_id: text for doc_id, _, text in semantic}
        data["ranking"]["semantic"] = [(doc_id, score) for doc_id, score, _ in semantic]
        data["ranking"]["hybrid"] = reciprocal_rank_fusion(
            [[doc_id for doc_id, _ in bm25], [doc_id for doc_id, _, _ in semantic]])

    data["ranks"] = {method: {doc_id: rank for rank, (doc_id, _) in enumerate(ranking, start=1)}
                     for method, ranking in data["ranking"].items()}
    return data


def closest_sentences(engine, passages, query_vector):
    # vektor kalimat disimpan, jadi potongan yang sama tidak dihitung dua kali
    saved = engine["sentence_vectors"]
    missing = [passage for passage in passages if passage not in saved]
    if missing:
        groups = [[s for s in RE_SENTENCE_END.split(passage) if s.strip()] for passage in missing]
        texts = ["passage: " + sentence for group in groups for sentence in group]
        vectors = engine["model"].encode(texts, normalize_embeddings=True)
        start = 0
        for passage, group in zip(missing, groups):
            saved[passage] = (group, vectors[start:start + len(group)])
            start += len(group)

    chosen = []
    for passage in passages:
        sentences, vectors = saved[passage]
        chosen.append(sentences[int((vectors @ query_vector).argmax())])
    return chosen


def top_results(engine, ranked_data, method, k, with_snippet=True):
    docs = engine["docs"]
    ranked = ranked_data["ranking"][method][:k]
    snippets = [""] * len(ranked)
    if with_snippet and method == "bm25":
        snippets = [make_snippet(docs[doc_id]["content"], ranked_data["query_terms"]) for doc_id, _ in ranked]
    elif with_snippet:
        passages = [ranked_data["passages"][doc_id] for doc_id, _ in ranked]
        snippets = closest_sentences(engine, passages, ranked_data["query_vector"])

    results = []
    for rank, ((doc_id, score), snippet) in enumerate(zip(ranked, snippets), start=1):
        results.append({
            "rank": rank, "doc_id": doc_id, "title": docs[doc_id]["title"], "url": docs[doc_id]["url"],
            "category": docs[doc_id]["topic_category"], "score": score, "snippet": snippet,
            "ranks": {name: ranks.get(doc_id) for name, ranks in ranked_data["ranks"].items()},
            "words": word_matches(ranked_data["query"], doc_id, engine["index"]),
        })
    return {"query_terms": ranked_data["query_terms"], "unknown_terms": ranked_data["unknown_terms"],
            "results": results}


def word_matches(query, doc_id, index):
    # kata query yang akar katanya ada atau tidak ada di artikel
    words = []
    for word in query.split():
        stems = preprocess(word)
        if stems:
            found = any(doc_id in index["postings"].get(stem, {}) for stem in stems)
            words.append({"kata": word, "ada": found})
    return words


def build_vocabulary(docs):
    # kata yang muncul minimal 3 kali di koleksi, dipakai untuk menebak salah ketik
    counts = {}
    for doc in docs.values():
        for word in re.findall(r"[a-z]{4,}", (doc["title"] + " " + doc["content"]).lower()):
            counts[word] = counts.get(word, 0) + 1
    return {word for word, count in counts.items() if count >= 3}


def suggest_query(query, vocabulary, index):
    words = query.lower().split()
    fixed = []
    for word in words:
        # kata yang berhasil diubah ke bentuk dasar dianggap kata Indonesia yang benar
        stems = preprocess(word)
        typo = stems == [word] and word not in vocabulary and word not in index["df"]
        close = get_close_matches(word, vocabulary, n=1, cutoff=0.83) if typo else []
        fixed.append(close[0] if close else word)
    return " ".join(fixed) if fixed != words else ""


def upper_bound(counts, metric):
    # nilai tertinggi yang mungkin dicapai, karena jumlah artikel relevan tiap query berbeda
    if metric == f"P@{K}":
        return float(np.mean([min(n, K) / K for n in counts]))
    if metric == f"R@{K}":
        return float(np.mean([min(n, K) / n for n in counts]))
    return 1.0


def build_summary(results):
    summary = pd.read_csv(SUMMARY_PATH)
    per_query = results.drop_duplicates("query_id")
    counts = {tipe: list(group["jumlah_relevan"]) for tipe, group in per_query.groupby("tipe")}

    groups = {}
    for name, rows in summary.groupby("kelompok", sort=False):
        limits = {}
        for metric in METRICS:
            if name == "rata-rata 3 tipe":
                limits[metric] = float(np.mean([upper_bound(c, metric) for c in counts.values()]))
            elif name == "semua query":
                limits[metric] = upper_bound(per_query["jumlah_relevan"], metric)
            else:
                limits[metric] = upper_bound(counts[name], metric)
        rows = rows.set_index("metode")
        groups[name] = {
            "nilai": {m: {metric: float(rows.loc[m, metric]) for metric in METRICS} for m in METHODS},
            "batas": {metric: round(value, 3) for metric, value in limits.items()},
        }
    return groups


def build_evaluation(engine):
    index, docs, semantic_index = engine["index"], engine["docs"], engine["semantic_index"]
    tfidf_model = build_tfidf_model(index)
    results = pd.read_csv(RESULTS_PATH)
    judgments = pd.read_csv(JUDGMENTS_PATH, encoding="utf-8-sig")
    queries = pd.read_csv(QUERIES_PATH)
    query_vectors = np.load(QUERY_VECTORS_PATH)

    items, examples = [], []
    for (_, row), vector in zip(queries.iterrows(), query_vectors):
        query_id, query = row["query_id"], row["query"]
        rankings = run_all_methods(query, vector, index, tfidf_model, semantic_index)
        ranks = {m: {doc_id: rank for rank, doc_id in enumerate(ids, start=1)} for m, ids in rankings.items()}

        judged = judgments[(judgments["query_id"] == query_id) & (judgments["relevan"] == 1)]
        doubtful = set(judged[judged["ragu"] == "ya"]["doc_id"])
        relevant = sorted(judged["doc_id"], key=lambda doc_id: ranks["Hybrid"][doc_id])
        scores = results[results["query_id"] == query_id].set_index("metode")

        items.append({
            "id": query_id, "query": query, "tipe": row["tipe"], "kebutuhan": row["kebutuhan_informasi"],
            "nilai": {m: {metric: float(scores.loc[m, column]) for metric, column in RESULT_COLUMNS.items()}
                      for m in METHODS},
            "relevan": [{
                "judul": docs[doc_id]["title"], "url": docs[doc_id]["url"], "ragu": doc_id in doubtful,
                "urutan": {m: ranks[m].get(doc_id) for m in METHODS},
                "kata": word_matches(query, doc_id, index),
            } for doc_id in relevant],
            "teratas": {m: [{"judul": docs[doc_id]["title"], "relevan": doc_id in relevant}
                            for doc_id in rankings[m][:K]] for m in METHODS},
        })

        if query_id in EXAMPLE_IDS:
            cosines = rank_semantic(vector, semantic_index, k=None)
            hybrid = reciprocal_rank_fusion([rankings["BM25"], rankings["Semantic"]])[:K]
            examples.append({
                "id": query_id, "query": query, "artikel": docs[relevant[0]]["title"],
                "kata": word_matches(query, relevant[0], index),
                "cosine": [{"judul": docs[doc_id]["title"], "skor": round(score, 4), "relevan": doc_id in relevant}
                           for doc_id, score, _ in cosines],
                "rrf": [{"judul": docs[doc_id]["title"], "skor": round(score, 5),
                         "bm25": ranks["BM25"].get(doc_id), "semantic": ranks["Semantic"][doc_id],
                         "relevan": doc_id in relevant} for doc_id, score in hybrid],
            })

    examples.sort(key=lambda item: EXAMPLE_IDS.index(item["id"]))
    return {
        "metode": METHODS, "metrik": METRICS, "kelompok": build_summary(results),
        "query": items, "contoh": examples, "rrf_k": RRF_K, "sebab": build_causes(items),
        "jumlah_label": len(judgments), "jumlah_ragu": int((judgments["ragu"] == "ya").sum()),
        "terpotong": sum(doc["content"].strip().endswith(":") for doc in docs.values()),
    }


def build_causes(items):
    by_id = {item["id"]: item for item in items}
    rows = []
    for query_id, title, text in CAUSES:
        article = next(a for a in by_id[query_id]["relevan"] if a["judul"] == title)
        rows.append({"id": query_id, "query": by_id[query_id]["query"], "judul": title,
                     "urutan": article["urutan"], "teks": text})
    return rows


def to_json(data):
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
