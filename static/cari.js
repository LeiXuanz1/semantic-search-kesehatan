const form = document.getElementById('form-cari');
const balon = document.getElementById('balon');
const kepala = document.querySelector('.hasil-atas');
let permintaan = 0;

function pilihArtikel(id) {
  document.querySelectorAll('[data-artikel]').forEach(t => t.setAttribute('aria-pressed', t.dataset.id === id));
  const artikel = JSON.parse(document.querySelector(`[data-id="${id}"]`).dataset.artikel);
  document.getElementById('artikel-terpilih').textContent = artikel.judul;
  document.querySelectorAll('.deret').forEach(d => dudukkan(d, artikel.ranks[d.dataset.deret]));
}

function siapkanBandingan() {
  const pertama = document.querySelector('.kolom-tiga > div:nth-child(3) [data-artikel]') || document.querySelector('[data-artikel]');
  if (pertama) pilihArtikel(pertama.dataset.id);
}

async function gantiHasil() {
  if (!form.reportValidity()) return;
  const alamat = form.action + '?' + new URLSearchParams(new FormData(form));
  const nomor = ++permintaan;
  balon.textContent = 'Mencari artikel.';
  try {
    const jawaban = await fetch(alamat);
    if (!jawaban.ok) throw new Error(jawaban.status);
    const baru = new DOMParser().parseFromString(await jawaban.text(), 'text/html');
    if (nomor !== permintaan) return;
    while (kepala.nextElementSibling) kepala.nextElementSibling.remove();
    kepala.after(...baru.querySelectorAll('.hasil-atas ~ section'));
    document.getElementById('judul').textContent = baru.getElementById('judul').textContent;
    balon.textContent = baru.getElementById('balon').textContent;
    document.getElementById('saran').innerHTML = baru.getElementById('saran').innerHTML;
    document.getElementById('durasi').textContent = baru.getElementById('durasi').textContent;
    document.title = baru.title;
    history.replaceState(null, '', alamat);
    siapkanBandingan();
  } catch {
    if (nomor === permintaan) balon.textContent = 'Hasil gagal dimuat. Pastikan python web.py masih berjalan, lalu klik Cari.';
  }
}

form.addEventListener('submit', () => {
  const tombol = form.querySelector('button');
  tombol.textContent = 'Mencari';
  tombol.setAttribute('aria-busy', 'true');
  balon.textContent = 'Mencari artikel.';
});
window.addEventListener('pageshow', () => {
  const tombol = form.querySelector('button');
  tombol.textContent = 'Cari';
  tombol.removeAttribute('aria-busy');
});

if (kepala) form.querySelectorAll('input[type=radio]').forEach(i => i.addEventListener('change', gantiHasil));

document.addEventListener('click', e => {
  const tombol = e.target.closest('[data-artikel]');
  if (!tombol) return;
  pilihArtikel(tombol.dataset.id);
  const terpilih = document.querySelector('.terpilih');
  if (terpilih.getBoundingClientRect().top < 0) terpilih.scrollIntoView();
});
siapkanBandingan();
