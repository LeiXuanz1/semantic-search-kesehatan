"""Membuka Loket Sehat seperti pengunjung biasa supaya aplikasinya tidak tidur.

Dijalankan terjadwal oleh .github/workflows/jaga_aplikasi.yml. Skrip ini mencari satu kalimat
dengan metode Semantic, jadi model embedding ikut diperiksa.
"""

import os
import sys
import time

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = os.environ["ALAMAT_APLIKASI"].rstrip("/")
PENCARIAN = "/?q=anak+terlalu+gemuk+apa+bahayanya&metode=semantic&k=5"
BATAS_DETIK = 600  # setelah tidur, model 471 MB harus diunduh lagi


def isi_halaman(page):
    # halaman Loket Sehat ada di dalam beberapa iframe
    for frame in page.frames:
        try:
            if frame.locator("#form-cari").count() > 0:
                return frame.locator("main").inner_text(timeout=5_000)
        except Exception:
            continue  # iframe sedang dimuat ulang
    return ""


def main():
    with sync_playwright() as p:
        page = p.chromium.launch().new_page()
        page.goto(URL + PENCARIAN, wait_until="domcontentloaded", timeout=60_000)

        tombol = page.get_by_role("button", name="get this app back up")
        try:
            tombol.wait_for(state="visible", timeout=15_000)
            print("Aplikasi sedang tidur, dibangunkan.")
            tombol.click()
        except PlaywrightTimeout:
            print("Aplikasi tidak sedang tidur.")

        mulai = time.time()
        while time.time() - mulai < BATAS_DETIK:
            isi = isi_halaman(page)
            if "Model tidak bisa dimuat" in isi:
                print("Model tidak bisa dimuat. Halaman dimuat ulang.")
                page.wait_for_timeout(20_000)
                page.reload(wait_until="domcontentloaded")
            if "Obesitas anak" in isi:
                print(f"Pencarian Semantic berhasil setelah {time.time() - mulai:.0f} detik.")
                page.wait_for_timeout(10_000)
                return 0
            page.wait_for_timeout(5_000)
        else:
            print(f"Hasil pencarian tidak muncul dalam {BATAS_DETIK} detik. Periksa log di Manage app.")

        page.screenshot(path="gagal.png", full_page=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
