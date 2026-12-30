import re
import pandas as pd

from preprocessing import PREPROCESSED_PATH, preprocess

RE_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


def load_documents():
    data = pd.read_csv(PREPROCESSED_PATH)
    docs = {}
    for _, row in data.iterrows():
        docs[row["doc_id"]] = {
            "title": row["title"],
            "url": row["url"],
            "content": row["content"],
            "topic_category": row["topic_category"],
        }
    return docs


def make_snippet(content, query_terms, max_chars=220):
    sentences = [s.strip() for s in RE_SENTENCE_END.split(content) if s.strip()]
    if not sentences:
        return ""

    best_sentence = sentences[0]
    best_hits = 0
    for sentence in sentences:
        hits = len(set(query_terms) & set(preprocess(sentence)))
        if hits > best_hits:
            best_sentence = sentence
            best_hits = hits

    if len(best_sentence) > max_chars:
        cut = best_sentence[:max_chars]
        best_sentence = cut.rsplit(" ", 1)[0] + " ..."   
    return best_sentence


def print_results(query, query_terms, unknown_terms, results, n_candidates, docs, method):
    print('\nQuery :', '"' + query + '"')
    print("Term  :", query_terms if query_terms else "-")
    if unknown_terms:
        print("Tidak ada di index (diabaikan):", unknown_terms)
    if not results:
        print("Tidak ditemukan dokumen yang cocok dengan query ini.")
        return

    print(f"Kandidat dari index: {n_candidates} dokumen | Top-{len(results)} ({method})\n")
    for rank, (doc_id, score) in enumerate(results, start=1):
        doc = docs[doc_id]
        print(f"{rank:>2}. [{score:.4f}] {doc['title']}  ({doc_id}, {doc['topic_category']})")
        print("    " + doc["url"])
        print("    " + make_snippet(doc["content"], query_terms))