const data = JSON.parse(document.getElementById('data').textContent);
const koma = (n, d = 3) => n.toFixed(d).replace('.', ',');
const el = id => document.getElementById(id);
const nama = m => m.startsWith('TF') ? 'TF-IDF' : m;
const NAMA_KELOMPOK = {'rata-rata 3 tipe': 'rata-rata tiga jenis', 'semua query': 'semua query', 'pendek-spesifik': 'istilah pendek', 'umum': 'topik umum', 'pertanyaan': 'bahasa sehari-hari'};
const ARTI = {
  'MAP': 'MAP mengukur seberapa depan semua artikel relevan muncul.',
  'MRR': 'MRR mengukur seberapa depan artikel relevan yang pertama muncul.',
  'P@5': 'P@5 adalah bagian dari lima hasil teratas yang relevan.',
  'R@5': 'R@5 adalah bagian artikel relevan yang masuk lima teratas.'
};
let terpilih, urut = null;

function tampilkanArtikel(i) {
  const a = terpilih.relevan[i];
  document.querySelectorAll('.deret').forEach(d => dudukkan(d, a.urutan[d.dataset.deret]));
  el('q-kata').innerHTML = a.kata.map(k => `<li class="${k.ada ? 'ada' : 'tidak'}"><span>${k.kata}</span><small>${k.ada ? 'ada' : 'tidak ada'}</small></li>`).join('');
  const ada = a.kata.filter(k => k.ada).length;
  el('q-ringkas').textContent = `Memuat ${ada} dari ${a.kata.length} kata pertanyaan.` + (a.ragu ? ' Label ini masih meragukan.' : '');
  el('q-url').href = a.url;
}

function pilihQuery(id) {
  terpilih = data.query.find(q => q.id === id);
  document.querySelectorAll('.tiket').forEach(t => t.setAttribute('aria-pressed', t.dataset.q === id));
  el('q-id').textContent = id;
  el('q-teks').textContent = terpilih.query;
  el('q-butuh').textContent = 'Yang dicari: ' + terpilih.kebutuhan + '.';
  el('pilih-artikel').innerHTML = terpilih.relevan.map((a, i) => `<option value="${i}">${a.judul}</option>`).join('');
  el('lima').innerHTML = ['BM25', 'Semantic', 'Hybrid', 'TF-IDF + cosine'].map(m => `<div><h3>${nama(m)}</h3><ol>${terpilih.teratas[m].map(t => `<li class="${t.relevan ? 'benar' : ''}">${t.judul}${t.relevan ? '<small>relevan</small>' : ''}</li>`).join('')}</ol></div>`).join('');
  tampilkanArtikel(0);
}

function pilihan(name) {
  return document.querySelector(`input[name="${name}"]:checked`).value;
}

function pertanyaanTampil() {
  const kelompok = pilihan('kelompok');
  const semua = kelompok === 'rata-rata 3 tipe' || kelompok === 'semua query';
  return data.query.filter(q => semua || q.tipe === kelompok);
}

function titik(metode, metrik) {
  // nilai yang berdekatan ditumpuk ke atas supaya semua titik terlihat
  const tumpukan = {};
  const isi = pertanyaanTampil().map(q => {
    const nilai = q.nilai[metode][metrik];
    const kotak = Math.round(nilai * 25);
    tumpukan[kotak] = (tumpukan[kotak] || 0) + 1;
    return {id: q.id, query: q.query, nilai, kotak, ke: tumpukan[kotak] - 1};
  });
  const jarak = Math.min(11, 52 / Math.max(1, ...Object.values(tumpukan).map(n => n - 1)));
  return isi.map(t => `<i data-titik="${t.id}" title="${t.id}: ${t.query} (${koma(t.nilai)})" style="left:${t.nilai * 100}%;bottom:${t.ke * jarak}px"></i>`).join('');
}

function sorotPertanyaan() {
  const id = el('sorot').value;
  document.querySelectorAll('[data-titik]').forEach(t => t.classList.toggle('disorot', t.dataset.titik === id));
  const q = data.query.find(q => q.id === id), metrik = pilihan('metrik');
  el('sorot-nilai').textContent = q ? ['Hybrid', 'Semantic', 'BM25', 'TF-IDF + cosine'].map(m => `${nama(m)} ${koma(q.nilai[m][metrik])}`).join(', ') + '.' : 'Satu titik adalah satu pertanyaan.';
}

function tampilkanSuhu() {
  const metrik = pilihan('metrik'), kelompok = pilihan('kelompok');
  const {nilai, batas} = data.kelompok[kelompok];
  const urutan = data.metode.map(m => [m, nilai[m][metrik]]).sort((a, b) => b[1] - a[1]);
  const tertinggi = urutan.filter(x => x[1] === urutan[0][1]).map(x => nama(x[0]));
  const berikut = urutan.find(x => x[1] < urutan[0][1]);

  el('suhu').innerHTML = ['Hybrid', 'Semantic', 'BM25', 'TF-IDF + cosine'].map(m => `<div class="termometer" data-metode="${m}"><span>${nama(m)}</span><div class="tabung"><i style="width:${nilai[m][metrik] * 100}%"></i>${batas[metrik] < 1 ? `<em style="left:${batas[metrik] * 100}%"></em>` : ''}</div><b>${koma(nilai[m][metrik])}</b><div class="titik-titik">${titik(m, metrik)}</div></div>`).join('')
    + '<div class="skala" aria-hidden="true"><span>0</span><span>0,5</span><span>1</span></div>';
  el('arti').textContent = ARTI[metrik] + (batas[metrik] < 1 ? ` Garis putih di ${koma(batas[metrik])} adalah nilai maksimum, karena sebagian pertanyaan punya ${metrik === 'P@5' ? 'kurang' : 'lebih'} dari lima artikel relevan.` : '');
  const awal = `Tertinggi: ${tertinggi.join(', ').replace(/, ([^,]*)$/, ' dan $1')} (${koma(urutan[0][1])}).`;
  el('simpulan').textContent = berikut ? `${awal} Selisih dengan ${nama(berikut[0])}: ${koma(urutan[0][1] - berikut[1])}.` : awal;
  sorotPertanyaan();
  tampilkanTabel();
}

function tampilkanTabel() {
  const kelompok = pilihan('kelompok');
  const semua = kelompok === 'rata-rata 3 tipe' || kelompok === 'semua query';
  const baris = pertanyaanTampil();
  if (urut) baris.sort((a, b) => a.nilai[urut].MAP - b.nilai[urut].MAP);
  el('tabel-ket').textContent = `${baris.length} pertanyaan${semua ? '' : ' (' + NAMA_KELOMPOK[kelompok] + ')'}, ${urut ? 'diurutkan dari yang terlemah di ' + nama(urut) : 'menurut nomor'}. Klik nama metode untuk mengurutkan, klik pertanyaan untuk melihat posisinya.`;
  el('tabel-ap').innerHTML = baris.map(q => {
    const maks = Math.max(...data.metode.map(m => q.nilai[m].MAP));
    return `<tr><th scope="row"><button type="button" data-buka="${q.id}"><b>${q.id}</b> ${q.query}</button></th>${data.metode.map(m => `<td class="${q.nilai[m].MAP === maks ? 'tinggi' : ''}">${koma(q.nilai[m].MAP)}</td>`).join('')}</tr>`;
  }).join('');
  document.querySelectorAll('.urut').forEach(t => t.closest('th').setAttribute('aria-sort', t.dataset.urut === urut ? 'ascending' : 'none'));
}

document.querySelectorAll('.tiket').forEach(t => t.addEventListener('click', () => pilihQuery(t.dataset.q)));
document.querySelectorAll('.saring input').forEach(i => i.addEventListener('change', tampilkanSuhu));
document.querySelectorAll('.urut').forEach(t => t.addEventListener('click', () => { urut = urut === t.dataset.urut ? null : t.dataset.urut; tampilkanTabel(); }));
el('sorot').addEventListener('change', sorotPertanyaan);
el('suhu').addEventListener('click', e => {
  const baris = e.target.closest('.titik-titik');
  if (!baris) return;
  const jarak = t => { const k = t.getBoundingClientRect(); return Math.hypot(k.left + k.width / 2 - e.clientX, k.top + k.height / 2 - e.clientY); };
  const dekat = [...baris.children].sort((a, b) => jarak(a) - jarak(b))[0];
  el('sorot').value = dekat.dataset.titik;
  sorotPertanyaan();
});
el('pilih-artikel').addEventListener('change', e => tampilkanArtikel(Number(e.target.value)));
document.addEventListener('click', e => {
  const tombol = e.target.closest('[data-buka]');
  if (!tombol) return;
  pilihQuery(tombol.dataset.buka);
  if (tombol.dataset.judul) {
    const i = terpilih.relevan.findIndex(a => a.judul === tombol.dataset.judul);
    el('pilih-artikel').value = i;
    tampilkanArtikel(i);
  }
  document.querySelector('.antrean').scrollIntoView();
  document.querySelector(`.tiket[data-q="${tombol.dataset.buka}"]`).focus({preventScroll: true});
});
pilihQuery('Q18');
tampilkanSuhu();
