import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from chunking import CHUNKS_PATH

ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = ROOT / "evaluation" / "queries.csv"
CHUNK_VECTORS_PATH = ROOT / "embeddings" / "chunk_vectors.npy"
QUERY_VECTORS_PATH = ROOT / "embeddings" / "query_vectors.npy"
INFO_PATH = ROOT / "embeddings" / "info.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_TOKENS = 512
BATCH_SIZE = 16


def load_model():
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MAX_TOKENS
    return model


def passage_text(title, text):
    return f"passage: {title}. {text}"


def encode_passages(model, chunks):
    texts = [passage_text(title, text) for title, text in zip(chunks["title"], chunks["text"])]
    return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                        show_progress_bar=True)


def encode_queries(model, queries):
    texts = ["query: " + query for query in queries]
    return model.encode(texts, normalize_embeddings=True)


def count_tokens(model, chunks):
    texts = [passage_text(title, text) for title, text in zip(chunks["title"], chunks["text"])]
    return [len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]]


def main():
    chunks = pd.read_csv(CHUNKS_PATH)
    queries = pd.read_csv(QUERIES_PATH)

    model = load_model()
    tokens = count_tokens(model, chunks)
    chunk_vectors = encode_passages(model, chunks)
    query_vectors = encode_queries(model, list(queries["query"]))

    CHUNK_VECTORS_PATH.parent.mkdir(exist_ok=True)
    np.save(CHUNK_VECTORS_PATH, chunk_vectors)
    np.save(QUERY_VECTORS_PATH, query_vectors)

    info = {
        "model": MODEL_NAME,
        "sumber": "https://huggingface.co/" + MODEL_NAME,
        "dimensi": int(chunk_vectors.shape[1]),
        "jumlah_potongan": len(chunks),
        "maks_token_model": MAX_TOKENS,
        "maks_token_potongan": max(tokens),
        "potongan_terpotong": sum(n > MAX_TOKENS for n in tokens),
        "perangkat": str(model.device),
        "query_id": list(queries["query_id"]),
        "query": list(queries["query"]),
        "versi": {name: version(name) for name in
                  ["sentence-transformers", "transformers", "torch", "numpy", "pandas"]},
    }
    INFO_PATH.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Embedding potongan:", chunk_vectors.shape, "| query:", query_vectors.shape)
    print("Token terpanjang  :", max(tokens), "| potongan yang terpotong:", info["potongan_terpotong"])
    print("Tersimpan di folder embeddings/")


if __name__ == "__main__":
    main()
