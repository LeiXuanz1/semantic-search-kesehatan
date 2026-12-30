# Loket Sehat

Pencarian artikel kesehatan berbahasa Indonesia untuk Tugas 3 mata kuliah Temu Kembali Informasi, Informatika Universitas Muhammadiyah Malang.

Program ini membandingkan TF-IDF, BM25, Semantic Search, dan Hybrid Search pada 204 artikel Wikipedia. Semantic Search memakai model [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small). Hybrid menggabungkan peringkat BM25 dan Semantic Search dengan Reciprocal Rank Fusion (k = 60).

Hasil pencarian tidak menggantikan pemeriksaan dokter.

## Hasil evaluasi

Rata-rata tiga tipe query dari 22 query uji.

| Metode | P@5 | R@5 | MRR | MAP |
|---|---|---|---|---|
| TF-IDF + cosine | 0,459 | 0,592 | 0,771 | 0,644 |
| BM25 | 0,540 | 0,730 | 0,936 | 0,779 |
| Semantic Search | 0,505 | 0,718 | 0,972 | 0,800 |
| Hybrid Search | 0,556 | 0,770 | 0,978 | 0,838 |

Selisih Hybrid, Semantic Search, dan BM25 belum signifikan (uji permutasi, p > 0,05).

## Menjalankan di komputer

Butuh Python 3.12.

```bash
pip install -r requirements.txt
python web.py
```

Buka http://127.0.0.1:5000. Model sekitar 471 MB diunduh otomatis saat pertama kali dijalankan.

Versi Streamlit menampilkan halaman yang sama:

```bash
streamlit run app.py
```

Versi daring: https://loket-sehat.streamlit.app. GitHub Actions membukanya tiap 6 jam supaya tidak tidur (`.github/workflows/jaga_aplikasi.yml`).

Untuk membuka notebook, pasang `requirements-notebook.txt`, lalu jalankan `notebook/tugas3.ipynb`.

## Mengulang dari awal

Hasil tiap tahap sudah tersimpan di repositori. Jalankan perintah ini hanya jika datanya diubah.

| Urutan | Perintah | Hasil |
|---|---|---|
| 1 | `python src/preprocessing.py` | `data/dataset_preprocessed.csv` |
| 2 | `python src/indexing.py` | `index/inverted_index.json` |
| 3 | `python src/chunking.py` | `data/chunks.csv` |
| 4 | `python src/embedding.py` | `embeddings/` |
| 5 | `python src/pooling.py` | `evaluation/pool.csv` |
| 6 | `python src/evaluation.py` | `evaluation/results.csv`, `evaluation/summary.csv` |

## Isi folder

| Folder atau berkas | Isi |
|---|---|
| `src/` | Prapemrosesan, index, keempat metode, dan evaluasi |
| `web.py`, `templates/`, `static/` | Prototipe web dengan Flask |
| `app.py`, `static/index.html` | Menampilkan prototipe yang sama di Streamlit |
| `data/` | Dataset asli, hasil prapemrosesan, dan potongan artikel |
| `evaluation/` | Query uji, label relevansi beserta alasannya, dan hasil evaluasi |
| `notebook/` | Notebook eksperimen |
| `percobaan_reranking/` | Percobaan reranking yang tidak dipakai di hasil akhir |

Label relevansi di `evaluation/penilaian.csv` disusun dengan bantuan AI.

## Sumber data

Isi artikel berasal dari [Wikipedia bahasa Indonesia](https://id.wikipedia.org), diambil 11 Oktober 2026, dengan lisensi [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Alamat tiap artikel ada di kolom `url`. Huruf Overpass dan Barlow Condensed memakai SIL Open Font License (`static/fonts/OFL.txt`).
