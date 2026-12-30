import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, render_template, request
from markupsafe import Markup, escape

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bm25 import B, K1
from embedding import MODEL_NAME, load_model
from indexing import load_index
from preprocessing import preprocess
from semantic_search import load_semantic_index
from snippet import load_documents
from web_data import SEARCH_METHODS, build_evaluation, build_vocabulary, rank_everything, suggest_query, to_json, top_results

METHOD_LABELS = {"hybrid": "Hybrid", "semantic": "Semantic", "bm25": "BM25", "banding": "Bandingkan"}
SCORE_NAMES = {"bm25": "skor BM25", "semantic": "cosine", "hybrid": "skor RRF"}
WAITING_ROOM = [
    "anak terlalu gemuk apa bahayanya",
    "wajah tiba-tiba lumpuh sebelah",
    "kenapa dada terasa panas seperti terbakar setelah makan",
    "ibu hamil sebaiknya makan apa",
    "orang tua mulai pikun dan lupa nama anggota keluarganya",
]
MAX_QUERY = 200
MAX_CACHE = 100

app = Flask(__name__)


@lru_cache(maxsize=1)
def get_engine():
    engine = {"index": load_index(), "docs": load_documents(),
              "semantic_index": load_semantic_index(), "model": None, "sentence_vectors": {}}
    try:
        engine["model"] = load_model()
    except Exception as error:
        print("Model tidak bisa dimuat, hanya BM25 yang tersedia:", error)
    return engine


@lru_cache(maxsize=1)
def get_evaluation():
    return build_evaluation(get_engine())


@lru_cache(maxsize=1)
def get_vocabulary():
    return build_vocabulary(get_engine()["docs"])


@lru_cache(maxsize=MAX_CACHE)
def get_ranking(query):
    return rank_everything(get_engine(), query)


@lru_cache(maxsize=MAX_CACHE)
def get_results(query, method, k, with_snippet):
    return top_results(get_engine(), get_ranking(query), method, k, with_snippet)


@app.template_filter("koma")
def decimal_comma(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


@app.template_filter("sorot")
def highlight(text, query_terms):
    out = []
    for piece in re.split(r"(\w[\w-]*)", text):
        if re.fullmatch(r"\w[\w-]*", piece) and set(preprocess(piece)) & set(query_terms):
            out.append(Markup("<mark>") + piece + Markup("</mark>"))
        else:
            out.append(escape(piece))
    return Markup("").join(out)


@app.context_processor
def shared_data():
    engine = get_engine()
    return {"jumlah_artikel": engine["index"]["N"], "jumlah_potongan": len(engine["semantic_index"]["doc_ids"]),
            "dimensi": engine["semantic_index"]["vectors"].shape[1], "nama_model": MODEL_NAME,
            "k1": K1, "b": B, "label_metode": METHOD_LABELS, "nama_skor": SCORE_NAMES}


@app.get("/")
def search_page():
    engine = get_engine()
    query = request.args.get("q", "").strip()[:MAX_QUERY]
    method = request.args.get("metode", "hybrid")
    if method not in METHOD_LABELS:
        method = "hybrid"
    k = 10 if request.args.get("k") == "10" else 5

    selected = SEARCH_METHODS if method == "banding" else [method]
    model_missing = engine["model"] is None and selected != ["bm25"]
    if model_missing:
        selected = ["bm25"]

    # halaman perbandingan hanya menampilkan judul, jadi kutipannya tidak perlu dihitung
    start = time.perf_counter()
    with_snippet = len(selected) == 1
    outputs = {name: get_results(query, name, k, with_snippet) for name in selected} if query else {}
    duration = time.perf_counter() - start
    unknown = outputs and next(iter(outputs.values()))["unknown_terms"]
    suggestion = suggest_query(query, get_vocabulary(), engine["index"]) if unknown else ""
    return render_template("cari.html", halaman="cari", query=query, metode=method, k=k, outputs=outputs,
                           model_hilang=model_missing, ruang_tunggu=WAITING_ROOM, maks=MAX_QUERY, durasi=duration, saran=suggestion,
                           kelompok=get_evaluation()["kelompok"])


@app.get("/cara-kerja")
def how_page():
    data = get_evaluation()
    examples = {"contoh": data["contoh"], "rrf_k": data["rrf_k"]}
    return render_template("cara_kerja.html", halaman="cara", data=data, data_json=to_json(examples))


@app.get("/evaluasi")
def evaluation_page():
    data = get_evaluation()
    return render_template("evaluasi.html", halaman="evaluasi", data=data, data_json=to_json(data))


@app.errorhandler(404)
def not_found(error):
    return render_template("kosong.html", halaman=""), 404


if __name__ == "__main__":
    print("Menyiapkan index, model, dan hasil evaluasi ...")
    get_evaluation()
    print("Siap. Buka http://127.0.0.1:5000 di browser. Tekan Ctrl+C untuk berhenti.")
    app.run(host="127.0.0.1", port=5000)
