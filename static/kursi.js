const KURSI = 10;
const KOLOM = 12.2;

function siapkanDeret(deret) {
  const baris = deret.querySelector('.kursi-kursi');
  let isi = '';
  for (let n = 1; n <= KURSI; n++) {
    isi += `<span class="satu-kursi"><svg aria-hidden="true"><use href="#kursi"/></svg><i>${n}</i></span>`;
  }
  isi += '<span class="orang"><svg aria-hidden="true" viewBox="0 0 60 120"><use href="#duduk"/></svg></span>';
  baris.innerHTML = isi;
}

function dudukkan(deret, urutan) {
  if (!deret.querySelector('.orang')) siapkanDeret(deret);
  const orang = deret.querySelector('.orang');
  const posisi = deret.querySelector('.deret-posisi');
  const duduk = urutan && urutan <= KURSI;

  orang.hidden = !urutan;
  orang.classList.toggle('berdiri', !duduk);
  orang.querySelector('use').setAttribute('href', duduk ? '#duduk' : '#berdiri');
  orang.style.left = ((duduk ? urutan - 0.5 : KURSI + 1.1) / KOLOM * 100) + '%';

  deret.querySelectorAll('.satu-kursi').forEach((kursi, i) => kursi.classList.toggle('terisi', i + 1 === urutan));
  posisi.textContent = urutan ? 'Urutan ' + urutan : 'Tidak ditemukan';
  posisi.classList.toggle('jauh', !duduk);
}
