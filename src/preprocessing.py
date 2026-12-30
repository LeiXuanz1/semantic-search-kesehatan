import json
import re
import unicodedata

from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "dataset_kesehatan_1.csv"
PREPROCESSED_PATH = ROOT / "data" / "dataset_preprocessed.csv"
FILTERED_OUT_PATH = ROOT / "data" / "filtered_out.csv"
STEM_CACHE_PATH = ROOT / "data" / "stem_cache.json"


NON_MEDICAL_DOCS = {
    "D92": "Metode penyaringan industri (osmosis terbalik), bukan topik kesehatan",
    "D94": "Biologi organisme pengurai (saprotrof)",
    "D97": "Zat dari rongga kepala paus (spermaceti)",
    "D103": "Ragi fermentasi bir/roti dan organisme model biologi",
    "D105": "Profil BUMN pengelola sumber daya air",
    "D126": "Profil BUMN pengelola sumber daya air",
    "D109": "Profil perusahaan barang konsumsi",
    "D127": "Biografi seekor kucing",
    "D129": "Alat masak tradisional",
    "D125": "Konsep dosa dalam ajaran agama (kerakusan)",
    "D133": "Isu lingkungan dan ketersediaan sumber daya air",
    "D87": "Konsep sosial dan hukum (kekerasan)",
    "D2": "Fasilitas NASA untuk astronaut Apollo; fokus sejarah antariksa",
    "D99": "Kesehatan hewan peliharaan, bukan kesehatan manusia",
    "D107": "Profil basis data milik lembaga pangan Eropa",
    "D111": "Sejarah sebuah peribahasa",
    "D112": "Larangan makanan menurut agama/budaya",
    "D135": "Makanan sisa dari tempat sampah; isu sosial/kemiskinan",
    "D88": "Konsep psikologi populer dan analisis sastra (alter ego)",
}


EXTRA_STOPWORDS = {
    "menjadi", "terjadi", "terjadinya", "menjadikan", "tersebut", "disebut",
    "disebutkan", "memiliki", "dimiliki", "merupakan", "berupa", "biasanya",
    "termasuk", "dilakukan", "melakukan", "mengalami", "dialami", "dikenal",
    "meliputi", "beberapa", "lebih", "sering", "seringkali", "banyak", "satu",
    "kali", "hingga", "sama", "paling", "atas", "mana", "seluruh", "salah",
    "semua", "suatu", "sebuah", "seorang", "seseorang", "kemudian", "sendiri",
    "meski", "meskipun", "bukan", "maupun", "bahkan", "sejak", "terus", "cukup",
    "sangat", "misalnya", "lalu", "tetap", "berbagai", "sebagainya", "antaranya",
    "diantaranya", "umumnya", "lainnya", "terdapat", "adanya", "melalui",
    "hati-hati", "masing-masing", "kadang-kadang", "kira-kira", "sama-sama",
    "lain-lain", "apa-apa", "tiba-tiba", "benar-benar", "sungguh-sungguh",
    "mana-mana", "lagi-lagi", "baru-baru",
    "bahasa", "inggris",
    "the", "of", "and", "or", "in", "to", "an", "is", "for", "with", "on", "by",
    "as", "at", "from", "that", "this", "be", "are",
}

STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS


stemmer = StemmerFactory().create_stemmer()

STEM_OVERRIDES = {
    "beri-beri": "beriberi",   
    "laba-laba": "labalaba",  
    "perawatan": "rawat",      
    "perawatannya": "rawat",
    "perawat": "rawat",
    "terawat": "rawat",
    "kerusakan": "rusak",     
    "perusakan": "rusak",
    "pengrusakan": "rusak",
    "gerakan": "gerak",        
    "gerakan-gerakan": "gerak",
}


if STEM_CACHE_PATH.exists():
    stem_cache = json.loads(STEM_CACHE_PATH.read_text(encoding="utf-8"))
else:
    stem_cache = {}


def stem(word):
    if word in STEM_OVERRIDES:
        return STEM_OVERRIDES[word]
    if word not in stem_cache:
        stem_cache[word] = stemmer.stem(word)
    return stem_cache[word]


def save_stem_cache():
    STEM_CACHE_PATH.write_text(json.dumps(stem_cache, ensure_ascii=False), encoding="utf-8")


RE_LATEX = re.compile(r"\{\\displaystyle[^}]*\}")
RE_TAG = re.compile(r"</?[a-zA-Z]+>")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_DASH = re.compile(r"[‐-―−]")
RE_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def clean_text(text):
    text = RE_LATEX.sub(" ", text)
    text = RE_TAG.sub(" ", text)
    text = RE_URL.sub(" ", text)
    text = text.lower()
    text = RE_DASH.sub(" ", text)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return text


def tokenize(text):
    return RE_TOKEN.findall(text)


def is_valid_term(term):
    return len(term) > 1 and not term.isdigit()


def preprocess(text):
    if not isinstance(text, str) or text.strip() == "":
        return []

    tokens = tokenize(clean_text(text))

    terms = []
    for token in tokens:
        if token in STOPWORDS:                     
            continue
        root = stem(token)                          

        if "-" in root:                             
            parts = []
            for part in root.split("-"):
                if part not in STOPWORDS:
                    parts.append(stem(part))
        else:
            parts = [root]

        for part in parts:
            if is_valid_term(part):                 
                terms.append(part)
    return terms


def load_raw():
    return pd.read_csv(RAW_PATH, encoding="utf-8-sig")


def validate(df):
    report = {"jumlah_awal": len(df)}

    required = ["doc_id", "title", "url", "content"]
    for col in required:
        report["kosong_" + col] = int(df[col].isna().sum())
    df = df.dropna(subset=required)

    is_blank = df["content"].str.strip() == ""
    report["konten_hanya_spasi"] = int(is_blank.sum())
    df = df[~is_blank]

    for col in ["doc_id", "url", "title", "content"]:
        report["duplikat_" + col] = int(df[col].duplicated().sum())
    df = df.drop_duplicates(subset="doc_id")
    df = df.drop_duplicates(subset="url")
    df = df.drop_duplicates(subset="content")

    report["jumlah_setelah_validasi"] = len(df)
    return df.reset_index(drop=True), report


def filter_relevance(df):
    is_removed = df["doc_id"].isin(NON_MEDICAL_DOCS.keys())
    removed = df.loc[is_removed, ["doc_id", "title", "topic_category", "url"]].copy()
    removed["alasan"] = removed["doc_id"].map(NON_MEDICAL_DOCS)
    kept = df[~is_removed]
    return kept.reset_index(drop=True), removed.reset_index(drop=True)


def build_preprocessed(df):
    df = df.copy()
    token_lists = []
    for title, content in zip(df["title"], df["content"]):
        token_lists.append(preprocess(title + ". " + content))
    df["tokens"] = [" ".join(tokens) for tokens in token_lists]
    df["n_tokens"] = [len(tokens) for tokens in token_lists]
    return df


def main():
    raw = load_raw()
    df, report = validate(raw)
    df, removed = filter_relevance(df)
    result = build_preprocessed(df)
    save_stem_cache()

    result.to_csv(PREPROCESSED_PATH, index=False, encoding="utf-8")
    removed.to_csv(FILTERED_OUT_PATH, index=False, encoding="utf-8")

    print("Validasi:")
    for key, value in report.items():
        print("  " + key + ":", value)
    print("Dokumen non-medis dibuang:", len(removed), "| tersisa:", len(result))
    print("Tersimpan:", PREPROCESSED_PATH.name, "dan", FILTERED_OUT_PATH.name)


if __name__ == "__main__":
    main()