import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_PATH = ROOT / "data" / "dataset_preprocessed.csv"
INDEX_PATH = ROOT / "index" / "inverted_index.json"


def build_index(doc_ids, token_lists):
    postings = {}
    doc_len = {}

    for doc_id, tokens in zip(doc_ids, token_lists):
        doc_len[doc_id] = len(tokens)
        for term in tokens:
            if term not in postings:
                postings[term] = {}
            if doc_id not in postings[term]:
                postings[term][doc_id] = 0
            postings[term][doc_id] += 1

    postings = {term: postings[term] for term in sorted(postings)}
    df = {term: len(docs) for term, docs in postings.items()}
    N = len(doc_len)
    avgdl = sum(doc_len.values()) / N

    return {"N": N, "avgdl": avgdl, "doc_len": doc_len, "df": df, "postings": postings}


def build_from_preprocessed():
    data = pd.read_csv(PREPROCESSED_PATH)
    doc_ids = list(data["doc_id"])
    token_lists = [str(text).split() for text in data["tokens"].fillna("")]
    return build_index(doc_ids, token_lists)


def save_index(index):
    INDEX_PATH.parent.mkdir(exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")


def load_index():
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def main():
    index = build_from_preprocessed()
    save_index(index)
    print("Index tersimpan:", INDEX_PATH.name)
    print("N =", index["N"], "dokumen | term unik =", len(index["postings"]),
          "| avgdl =", round(index["avgdl"], 1))


if __name__ == "__main__":
    main()