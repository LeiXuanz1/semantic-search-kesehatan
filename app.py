from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import streamlit as st
import streamlit.components.v1 as components

import web

STATIC_DIR = Path(__file__).resolve().parent / "static"

st.set_page_config(page_title="Loket Sehat", page_icon="🩺", layout="wide")

# halaman web mengisi seluruh layar, tampilan bawaan Streamlit tertutup
st.markdown("""
<style>
[data-testid="stCustomComponentV1"] {
  position: fixed; inset: 0; z-index: 1000000;
  width: 100% !important; height: 100% !important; border: 0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model dan index. Pembukaan pertama bisa beberapa menit.")
def prepare():
    web.get_evaluation()
    web.get_vocabulary()


def get_page(address):
    # halaman dibuat oleh web.py, jadi versi Flask dan Streamlit selalu sama
    html = web.app.test_client().get(address).get_data(as_text=True)
    return html.replace("/static/", "")


def address_from_url():
    params = st.query_params.to_dict()
    address = "/" + params.pop("halaman", "")
    return address + "?" + urlencode(params) if params else address


def address_to_url(address):
    parts = urlsplit(address)
    params = dict(parse_qsl(parts.query))
    if parts.path != "/":
        params["halaman"] = parts.path.strip("/")
    st.query_params.from_dict(params)


prepare()

# klik di halaman dikirim oleh static/index.html berupa nomor dan alamat tujuan
clicked = st.session_state.get("web")
if clicked and clicked["nomor"] != st.session_state.get("nomor"):
    st.session_state["nomor"] = clicked["nomor"]
    address_to_url(clicked["alamat"])

address = address_from_url()
show_page = components.declare_component("loket_sehat", path=str(STATIC_DIR))
show_page(html=get_page(address), alamat=address, nomor=st.session_state.get("nomor"), key="web")

# jika model gagal diunduh, coba lagi di kunjungan berikutnya
if web.get_engine()["model"] is None:
    prepare.clear()
    web.get_engine.cache_clear()
    web.get_ranking.cache_clear()
    web.get_results.cache_clear()
