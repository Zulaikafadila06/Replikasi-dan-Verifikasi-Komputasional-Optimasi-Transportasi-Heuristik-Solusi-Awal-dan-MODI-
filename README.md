# Replikasi-dan-Verifikasi-Komputasional-Optimasi-Transportasi-Heuristik-Solusi-Awal-dan-MODI-
Replikasi dan Verifikasi Komputasional Optimasi Transportasi: Heuristik Solusi Awal dan Metode Potensial (MODI) 
Proyek UAS **Teknik Optimasi**, Program Studi S1 Sains Data, Universitas Negeri Surabaya (TA 2026/2027).
Proyek ini mereplikasi artikel:

> Szkutnik-Rogoż, J., Ziółkowski, J., Małachowski, J., & Oszczypała, M. (2021).
> *Mathematical Programming and Solution Approaches for Transportation Optimisation in Supply Network.*
> Energies, 14(21), 7010. https://doi.org/10.3390/en14217010

Artikel asli memakai GNU Octave 3.4.3 dan belum memuat metode potensial pada kodenya. Di sini seluruh algoritma ditulis ulang **dari awal (from scratch)** dengan Python (NumPy), dilengkapi metode potensial (MODI), lalu **divalidasi** terhadap `scipy.optimize.linprog` dan `networkx`.

## Masalah

Masalah transportasi seimbang: 6 pemasok (P1-P6), 8 penerima (S1-S8), total pasokan = total permintaan = 200 satuan muatan.

- Variabel keputusan: x_ij (muatan dari pemasok i ke penerima j), 48 variabel, 14 kendala persamaan (1 redundan, rank = 13).
- Fungsi tujuan: minimumkan Z = sum c_ij x_ij.
- Data: Tabel 3 artikel (ditranspos: baris = pemasok, kolom = penerima), disimpan di `data/transport_poland.csv`.

Catatan: c_ij diperlakukan sebagai **jarak** (km menurut artikel), karena jumlah c_ij pada rute aktif sama persis dengan Tabel 15 artikel. Jadi nilai objektif bermakna satuan muatan x jarak, bukan euro.

## Isi Repositori

```
.
├── app.py                      # dasbor Streamlit (opsional)
├── requirements.txt
├── uasoptimasi_fixed.ipynb     # notebook: membuat dan menjalankan seluruh proyek
├── data/
│   └── transport_poland.csv    # biaya, pasokan, permintaan
├── src/
│   ├── figures.py              # visualisasi hasil
│   ├── heuristics.py           # NW, Row Minimum, Least Cost, VAM
│   ├── modi.py                 # metode potensial (MODI)
│   ├── validate.py             # validasi: SciPy linprog + NetworkX
│   ├── experiments.py          # konvergensi dan sensitivitas
│   ├── emisi.py                # jarak, bahan bakar, CO2
│   └── analysis.py             # fungsi pendukung dasbor
└── results/
    ├── konvergensi.png
    ├── biaya_vs_jarak.png
    └── rentang_biaya.csv
```

## Cara Menjalankan

Python 3.9 atau lebih baru.

```bash
pip install -r requirements.txt
```

**Opsi A: notebook (paling mudah).** Buka `uasoptimasi_fixed.ipynb`, lalu jalankan semua sel dari atas ke bawah. Notebook menulis seluruh berkas (data, `src/`, `app.py`) dan menjalankannya, jadi tidak perlu mengunggah apa pun.

**Opsi B: skrip.** Jalankan dari dalam folder `src/`:

```bash
cd src
python figures.py        # visualisasi hasil
python heuristics.py     # empat heuristik: cek biaya awal vs artikel
python modi.py           # MODI: lintasan perbaikan vs Tabel 14
python validate.py       # validasi vs linprog dan networkx
python experiments.py    # konvergensi dan sensitivitas (gambar ke ../results)
python emisi.py          # jarak, bahan bakar, CO2
```

**Dasbor (opsional)**, dari folder utama:

```bash
streamlit run app.py
```

Di Windows, bila perintah `streamlit` tidak dikenali: `python -m streamlit run app.py`.

Seluruh perhitungan deterministik (tanpa bilangan acak), jadi hasilnya sama di setiap perangkat.

## Hasil Utama

**1. Biaya solusi awal sama persis dengan artikel**

| Metode | Biaya awal | Deviasi dari optimum | Iterasi MODI (kode ini) | Iterasi (artikel) |
|---|---|---|---|---|
| Northwest Corner | 165.109 | 61,6% | 12 | 12 |
| Row Minimum | 119.478 | 17,0% | 7 | 7 |
| Least Cost | 114.888 | 12,5% | 5 | 6 |
| VAM | 102.152 | 0% | 0 | 0 |

**2. Optimum 102.152, tervalidasi tiga cara.** MODI, `scipy.optimize.linprog` (HiGHS), dan `networkx.min_cost_flow` memberi nilai dan matriks solusi yang sama. Variabel dual cocok (setelah normalisasi u1 = 0), dualitas kuat terpenuhi (Z* = W* = 102.152), dan tidak ada sel nonbasis dengan indikator nol, sehingga **optimum unik**.

**3. Lintasan perbaikan.** Lintasan biaya NW, Row Minimum, dan VAM identik dengan Tabel 14 artikel. Pada Least Cost, kode ini 5 iterasi (artikel 6): empat langkah awal sama dan titik akhir sama, tetapi artikel menampilkan 105.503 pada langkah kelima, sedangkan dari solusi yang sama pivot standar hanya menghasilkan 102.201 atau 106.191. Penyebabnya belum dapat dipastikan.

**4. Sensitivitas.** Harga bayangan (kenaikan biaya optimal bila 1 satuan muatan tambahan dikirim dari P_i ke S_j) adalah u_i + v_j, diverifikasi dengan menyelesaikan ulang LP. Rentang c_ij yang menjaga solusi optimal tetap dihitung analitik lewat siklus dan diverifikasi (`results/rentang_biaya.csv`). Rentang hanya berlaku selama basis optimal tidak berubah.

**5. Jarak, bahan bakar, dan CO2.** Jarak aktif (jumlah c_ij pada rute terpakai) cocok dengan Tabel 15 artikel. Rasio CO2/jarak = 0,44 kg/km dan BBM/jarak = 0,28 L/km konstan pada seluruh data artikel, sehingga CO2 dan BBM hanyalah fungsi linear jarak. Optimum biaya (jarak aktif 7.030) bukan optimum jarak: solusi Row Minimum iterasi ke-4 berjarak 6.559 tetapi 4,4% lebih mahal. Angka ini hanya yang terbaik di antara solusi yang dilalui MODI, bukan optimum jarak sebenarnya.

## Catatan Temuan terhadap Artikel

- Istilah "degenerated" pada artikel dipakai untuk solusi dengan 13 sel basis, padahal secara baku itu **non-degenerate**.
- Langkah 4 algoritma artikel berbunyi "go to step 4" (kemungkinan salah ketik untuk step 5).
- Angka penghematan CO2 tertulis 2053,5 kg di satu tempat dan 2053,3 kg di tempat lain; hasil hitung yang benar 4939,4 - 2886,0 = 2053,5 kg. Angka "58,0%" bukan penurunan: 2886,0/4939,4 = 58,4%, sedangkan penurunannya 41,6%.
- Persamaan kendala pada artikel memakai indeks yang tidak konsisten dengan susunan Tabel 3.
- Artikel memakai konvensi tanda potensial yang berlawanan (c + u + v = 0); di sini dipakai konvensi baku (u + v = c, optimal bila semua d_ij >= 0).

## Batasan

- Hanya masalah satu produk dan seimbang pada data artikel. Kasus tak seimbang didukung lewat simpul dummy, tetapi pengujian utama pada data seimbang.
- Faktor bahan bakar dan CO2 diambil dari angka artikel (dihitung penulis asli dengan VECTO), tidak dihitung ulang.
- `load_data` di `src/heuristics.py` mengasumsikan format CSV 8 penerima; dasbor memakai pembaca sendiri dan menerima ukuran lain.
- Dasbor Streamlit bersifat opsional dan hanya diuji pada tingkat logika dan sintaks.

## Lisensi dan Rujukan

Kode untuk keperluan akademik. Data berasal dari artikel di atas (CC BY 4.0). Pustaka: NumPy, SciPy, NetworkX, pandas, Matplotlib, Streamlit.
