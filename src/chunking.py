from pathlib import Path

import pandas as pd

from preprocessing import PREPROCESSED_PATH, RE_LATEX, RE_TAG, RE_URL
from snippet import RE_SENTENCE_END

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "chunks.csv"
MAX_WORDS = 200
MIN_WORDS = 40


def clean_markup(text):
    # hanya sisa markup yang dibuang; huruf besar, tanda baca, dan stopword tetap ada
    for pattern in [RE_LATEX, RE_TAG, RE_URL]:
        text = pattern.sub(" ", text)
    return " ".join(text.split())


def split_sentences(text):
    sentences = []
    for sentence in RE_SENTENCE_END.split(text):
        words = sentence.split()
        for start in range(0, len(words), MAX_WORDS):
            sentences.append(words[start:start + MAX_WORDS])
    return sentences


def make_chunks(text):
    chunks = []
    current = []
    for sentence in split_sentences(clean_markup(text)):
        if current and len(current) + len(sentence) > MAX_WORDS:
            chunks.append(" ".join(current))
            current = []
        current = current + sentence
    if chunks and len(current) < MIN_WORDS:
        chunks[-1] += " " + " ".join(current)      # sisa pendek digabung ke potongan sebelumnya
    else:
        chunks.append(" ".join(current))
    return chunks


def build_chunks():
    data = pd.read_csv(PREPROCESSED_PATH)
    rows = []
    for _, doc in data.iterrows():
        for number, text in enumerate(make_chunks(doc["content"]), start=1):
            rows.append({"doc_id": doc["doc_id"], "chunk_no": number,
                         "title": doc["title"], "text": text})
    return pd.DataFrame(rows)


def main():
    chunks = build_chunks()
    chunks.to_csv(CHUNKS_PATH, index=False)
    per_doc = chunks.groupby("doc_id").size()
    words = chunks["text"].str.split().str.len()
    print("Dokumen:", len(per_doc), "| potongan:", len(chunks))
    print("Potongan per dokumen: median", int(per_doc.median()), "| maks", per_doc.max())
    print("Kata per potongan   : median", int(words.median()), "| maks", words.max())


if __name__ == "__main__":
    main()
