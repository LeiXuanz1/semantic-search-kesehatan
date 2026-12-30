const data = JSON.parse(document.getElementById('data').textContent);
const koma = (n, d) => n.toFixed(d).replace('.', ',');
const el = id => document.getElementById(id);

function tampilkan(i) {
  const c = data.contoh[i];
  document.querySelectorAll('[data-i]').forEach(t => t.setAttribute('aria-pressed', Number(t.dataset.i) === i));
  document.querySelectorAll('[data-isi]').forEach(s => s.textContent = c[s.dataset.isi]);

  el('kata').innerHTML = c.kata.map(k => `<li class="${k.ada ? 'ada' : 'tidak'}"><span>${k.kata}</span><small>${k.ada ? 'ada' : 'tidak ada'}</small></li>`).join('');
  const ada = c.kata.filter(k => k.ada).length;
  el('kata-ringkas').textContent = `${ada} dari ${c.kata.length} kata ada di artikel. Kata umum seperti "dan" dilewati.`;

  const skor = c.cosine.map(a => a.skor);
  const maks = skor[0], min = skor[skor.length - 1];
  const kiri = s => (s - min) / (maks - min) * 100;
  el('sebaran').innerHTML = c.cosine.map(a => `<i class="${a.relevan ? 'benar' : ''}" style="left:${kiri(a.skor)}%" title="${a.judul}: ${koma(a.skor, 3)}"></i>`).join('')
    + `<span class="ujung-kiri">${koma(min, 3)}</span><span class="ujung-kanan">${koma(maks, 3)}</span>`;
  const urutan = c.cosine.findIndex(a => a.relevan) + 1;
  const kelima = c.cosine[4].skor;
  el('sebaran-ringkas').textContent = `Garis oranye: artikel relevan. Yang pertama ada di urutan ${urutan}. Skor urutan 1 dan 5 berselisih ${koma(maks - kelima, 3)}.`;

  el('tabel-rrf').innerHTML = c.rrf.map((a, n) => `<tr class="${a.relevan ? 'relevan' : ''}"><td>${n + 1}</td><th scope="row">${a.judul}</th><td>${a.bm25 ?? 'tidak ada'}</td><td>${a.semantic}</td><td>${koma(a.skor, 5)}</td></tr>`).join('');
}

function hitung() {
  const a = Number(el('r-bm25').value), b = Number(el('r-sem').value), k = data.rrf_k;
  el('o-bm25').textContent = a;
  el('o-sem').textContent = b;
  el('rumus').innerHTML = `1/(${k} + ${a}) + 1/(${k} + ${b}) = <b>${koma(1 / (k + a) + 1 / (k + b), 5)}</b>`;
}

document.querySelectorAll('[data-i]').forEach(t => t.addEventListener('click', () => tampilkan(Number(t.dataset.i))));
el('r-bm25').addEventListener('input', hitung);
el('r-sem').addEventListener('input', hitung);
tampilkan(0);
hitung();
