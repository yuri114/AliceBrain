# AliceBrain

**📖 Ringkasan** &nbsp;|&nbsp; [📘 Panduan](PANDUAN.md)

---

Model bahasa transformer berbahasa Indonesia yang dibangun **dari nol** di C++/CUDA, tanpa framework ML:
autograd sendiri, kernel GPU sendiri, tokenizer BPE sendiri, sampai pretraining, SFT, dan DPO.

## Kenapa proyek ini ada

AliceBrain dirancang sebagai **kepala bahasa** dalam sebuah sistem AI modular. Alih-alih satu model besar yang
harus menguasai segalanya, tugasnya dibagi: AliceBrain hanya memegang **satu fungsi, yaitu berbahasa**
(memahami pesan dan menyusun balasan yang wajar), tanpa dibebani pengetahuan dunia sama sekali.

Pengetahuan dan keahlian khusus nantinya dipegang oleh **model-model spesialis di bawahnya**, dengan AliceBrain
sebagai inti bahasa yang menjadi dasar bagi mereka. Karena hanya memegang satu fungsi, model ini bisa tetap kecil.

Tujuan tahap sekarang: **bisa bercakap-cakap dengan wajar di domain obrolan sehari-hari.**

## Spesifikasi

| Komponen | Isi |
|---|---|
| Arsitektur | Transformer decoder Pre-LN, 2 atau 4 lapis, 4 head, weight tying, konteks 64 token |
| Tokenizer | BPE byte-level, 8.000 token (`tokenizer/`) |
| Engine CPU | autograd tensor + OpenMP, format checkpoint (`engine/`) |
| Engine GPU | CUDA full-residency, matmul FP32, bobot induk, state optimizer, embedding, dan aliran residual float (16 byte per parameter saat training), Adam satu kernel, batching paralel, proyeksi Q/K/V digabung (`engine_gpu/`) |
| Platform | Linux (utama) dan Windows; urutan data latih sama persis di keduanya |
| Optimizer | AdamW + cosine decay, warmup, gradient clipping |
| Tahap latih | pretraining → SFT (loss hanya balasan) → DPO iteratif |
| Pemilihan balasan | kolam 8 calon (nucleus) + MMI (`pilih_mmi.py`) |
| Korpus | ~113 juta token dialog sintetis berbahasa Indonesia |

Ukuran model (semua 4 head, d_ff = 4 × d_model, vocab 8.000):

| Model | Lapis | d_model | Parameter | Status |
|---|---|---|---|---|
| d116 | 2 | 116 | 1.268.688 | selesai |
| d232 | 2 | 232 | 3.175.264 | selesai |
| d464 | 2 | 464 | 8.926.080 | selesai, juara sebelumnya (dengan DPO) |
| L4 d356 | 4 | 356 | 8.975.640 | selesai, **model terbaik** (dengan DPO) dan loss terbaik |
| d696 | 2 | 696 | 17.260.448 | selesai |
| L4 d520 | 4 | 520 | 17.200.240 | ditunda sampai optimasi engine tuntas |

## Progres

- **Model terbaik:** L4 d356 (9 juta parameter, 4 lapis) + DPO + MMI. Rantai DPO d464 diulang persis di L4 dengan
  pasangan berlabel yang sama, lalu diadu dengan juara lama di 300 pesan baru. Panel juri berpasangan memilih
  **L4 41 : 22** (p = 0,023), dan cek manual tidak menemukan satu pun putusan yang berlawanan. Balasan layak
  **61,7%** lawan 58,0%, salah tangkap lebih sedikit, dan loss kefasihan lebih baik.
- **Juara sebelumnya:** d464 (8,9 juta parameter, 2 lapis), pretraining → SFT → DPO 3 putaran + MMI, sekitar 56%
  balasan layak di uji DPO terakhirnya.
- **Yang terbukti menolong:** SFT khusus balasan, kapasitas model (d232 → d464), MMI, dan DPO
  sampai putaran 3. DPO putaran 4 sudah jenuh.
- **Kapasitas dan kedalaman:** d696 (17,3 juta parameter, 2 lapis) dan L4 d356 (9 juta parameter, 4 lapis)
  sama-sama menurunkan loss sekitar 0,07 di set uji bersih. Sebelum DPO, uji bicaranya masih seri dengan d464.
  4 lapis dengan separuh parameter mengalahkan d696 di loss, jadi kedalaman adalah cara termurah menurunkan loss,
  dan sesudah DPO keunggulan L4 itu akhirnya terlihat di uji bicara.
- **Engine FP32 jadi produksi (23 Des 2026):** matmul FP32 dan penggabungan proyeksi Q/K/V, 2,0–2,5× lebih cepat
  dari engine df64. Lolos validasi run penuh 9 juta parameter terhadap hasil lama: val keempat epoch pretraining,
  val SFT, dan set kontrol semuanya berada dalam ±0,003 dari acuan (batasnya ±0,010).
- **Paket optimasi 1 jadi produksi (24 Des 2026):** kernel matmul baru, Adam satu kernel, sinkronisasi CPU–GPU
  dikurangi, dan penyimpanan float. Langkah training 1,51× lebih cepat lagi, VRAM training −29% (1.026 → 734 MiB),
  memori training 32 → 16 byte per parameter. Lolos validasi run penuh terhadap engine df64 dan FP32 (semua dalam ±0,010).
- **Paket optimasi 2 jadi produksi (25 Des 2026):** tujuh perubahan engine yang tidak mengubah satu bit pun hasil
  hitungan (diuji tensor per tensor): LayerNorm dan atensi terlebur, matmul memuat data 4 sekaligus, dX dan dW dihitung
  bersamaan, serta buffer FFN, logit, dan alokasi VRAM dipakai ulang. Langkah training **34,5 → 24,4 ms (−29%)**, VRAM
  training **624 → 440 MiB (−29%)**.
- **Model jadi bisa disimpan 8-bit (25 Des 2026):** juara 72 MB → **9 MB (INT8, tanpa kerugian)** atau **5,8 MB** (campuran
  8/4-bit, loss +0,005, masih perlu uji bicara). Semua program membaca berkas ini langsung. Inferensi CPU kini bisa
  **memegang bobot 8/4-bit di memori** (`generate_ringan` mode `q`): RAM proses 41 MB (f32) → **17–22 MB**, teks identik
  bit dengan model yang didekuantisasi penuh.
- **Inferensi CPU 3,5× lebih cepat (25 Des 2026):** perkalian matriks berblok menggantikan perkalian per posisi saat jendela
  konteks bergeser; 400 token 14,8 → 4,3 detik, teks identik bit dengan versi lama (48/48 kasus).
- **Berikutnya:** [peta jalan optimasi](#peta-jalan-optimasi) di skala 9 juta parameter. Model baru diperbesar
  (L4 d520, 17,2 juta parameter) sesudah optimasi ini tuntas.
- **Batas yang diketahui:** pemilih dalam kolam mentok di AUC ~0,6. Hambatan utamanya ada pada
  pemahaman model, bukan pada cara memilih balasan.

## Peta jalan optimasi

Dikerjakan di L4 d356 (9 juta parameter) karena acuannya lengkap. Setiap perubahan angka divalidasi dengan run penuh
terhadap hasil lama, dengan batas yang ditetapkan sebelum hasil keluar.

Titik awal: 50 ms per langkah (batch 16), dan **32 byte memori per parameter** saat training, karena bobot induk dan
state optimizer masih double. Checkpoint 72 MB.

| Urutan | Langkah | Sasaran |
|---|---|---|
| 1 | ~~Validasi engine FP32~~ **selesai, setara** | engine cepat jadi produksi |
| 2 | ~~Kernel matmul baru, kepala keluaran membaca float, Adam satu kernel, sinkronisasi CPU–GPU dikurangi, bobot induk dan state optimizer float, aliran residual float~~ **selesai, setara** | ~1,5–2× lebih cepat; memori training 32 → 16–20 byte per parameter |
| 3 | Kuantisasi per matriks berdasarkan sensitivitas; embedding token sering presisi tinggi, token langka 4-bit (tanpa training) | **selesai di CPU:** berkas 72 MB → 9 MB (INT8, tanpa kerugian) atau 5,8 MB (campuran, loss +0,005); inferensi CPU memegang bobot 8/4-bit di memori (RAM 41 → 17–22 MB, identik bit); versi GPU belum |
| 4 | ~~Paket 4: ukuran ubin dan split-K matmul dipilih per bentuk dari tabel hasil sapuan (`sapu_mm.cu`)~~ **selesai, tidak dipasang** | langkah penuh tidak lebih cepat di GPU ini (terikat daya 80 W); alat tetap berguna untuk GPU lain |
| 5 | Lintasan uji algoritma: run proksi 1 epoch (~40 menit), derau 3 seed, LR baseline dicek, waktu GPU setara | ✓ selesai 27 Des: ambang dikunci 0,010, LR 0,0012 di d356 dan d232 |
| 6 | Kandidat algoritma, murah dulu: ~~dimensi ramah kernel (d_head 89 → 88)~~ seri, ~~RMSNorm~~ seri, ~~SwiGLU~~ kalah (tak stabil), ~~RoPE~~ kalah, optimizer Muon: seri di kernel lama, **menang** di kernel baru di d356 (A5b −0,018, waktu GPU setara), tapi cek skala d232 seri (−0,008) → ditutup, tidak dipasang | loss lebih rendah pada waktu GPU yang sama; pemenang dikonfirmasi run penuh dan diulang di model lebih kecil |
| 7 | Tensor core BF16 sesudah arsitektur final, lalu tabel matmul disapu ulang | prototipe −26% per langkah; butuh run validasi |
| 8 | Nanti, saat model besar: Adam 8-bit, gradient checkpointing; kuantisasi versi GPU | memori 2–4× lagi |

TF32 dicoret (hanya 1,0–1,3× di bentuk matriks ini). Batch lebih besar tidak layak demi kecepatan (+8–12%), tapi
boleh diuji sebagai pengaturan belajar di lintasan uji. Sejak 26 Des peta jalan punya dua jalur: **sistem** (matematika sama,
dihitung lebih cepat) dan **algoritma** (loss lebih rendah untuk komputasi yang sama). Tujuannya algoritma paling efisien
untuk model ini sendiri, dengan algoritma dan kernel dirancang bersama.

Persiapan lintasan uji (26 Des) menemukan dua hal sebelum run pertama. Argumen `fraksi_train` pada pretraining ternyata
diam-diam diabaikan bila berkas validasi diberikan terpisah, yang selalu dipakai sejak Agustus. Selain itu, korpus pretraining
diawali ~5,8% sumber lain (pasangan percakapan terjemahan formal), sehingga memotong bagian awal korpus akan menggeser campuran
datanya. Pretraining kini punya flag `fraksi=<f>` yang mengambil data secara rata dari seluruh korpus, dan argumen lama
memberi peringatan bila diisi. Tanpa flag, hasilnya sama seperti sebelumnya.

Tahap pertama lintasan uji (d356, 26 Des) selesai. Tiga seed baseline memberi val 2,7723 / 2,7747 / 2,7810 (SD 0,0045),
sehingga ambang menang dikunci **0,010** sebelum kandidat pertama. LR 0,0008 setara dengan 0,0012 (beda +0,0015), sedangkan
LR 0,0018 tidak stabil (norma gradien sampai 24.902, val 3,0993). LR baseline tetap 0,0012: berada di dataran, tapi dekat
tepi stabilitas.
Di model kecil d232 (4,5 jt param), LR 0,0024 juga setara dengan 0,0012 (beda +0,0069), jadi LR 0,0012 dipakai di kedua ukuran. Derau antar-seed d232 lebih besar (SD 0,0070, tiga seed 2,8751 / 2,8754 / 2,8874).

Kandidat pertama, A1, mengganti d_head 89 menjadi 88 (d352 ff1408, parameter −1,9%). Bentuk ini 4,7% lebih cepat per langkah
(r = 0,953), jauh melebihi pengurangan komputasinya, karena 88 kelipatan 4 sehingga kernel tidak jatuh ke jalur skalar.
Supaya waktu GPU setara, baseline pembandingnya dijalankan dengan `fraksi=0.953`. Jalur kernel d_head 88 sudah dicek lawan
FP64: galatnya setara dengan d356.

Hasil A1 (27 Des): **seri, tidak dipakai**. Pada waktu GPU yang sama d352 lebih baik di kedua seed (−0,0108 dan −0,0050),
tapi rata-ratanya −0,0079, di bawah ambang 0,010. Dimensi yang lebih kecil sedikit rugi per langkah, dan percepatan 4,7%
cuma menebusnya. Temuan sampingan: memotong 4,7% data menaikkan val +0,018, jadi proksi 1 epoch sangat peka pada jumlah
langkah dan perbandingan waktu setara memang wajib.

Kandidat kedua, A2, mengganti LayerNorm dengan RMSNorm (tanpa rata-rata dan tanpa beta) di semua norma. Penandanya disimpan
di header checkpoint tanpa mengubah format lama, dan pretraining memakainya lewat flag `norma=rms`. Jalur LayerNorm tetap
identik bit dengan produksi. RMSNorm sudah dicek lawan turunan numerik, lawan autograd CPU, dan lawan FP64. Kecepatannya sama
dengan LayerNorm (r = 1,000), karena norma hanya bagian kecil dari satu langkah. Jadi A2 murni diuji dari mutu belajarnya.

Hasil A2 (30 Des): **seri, tidak dipakai**. RMSNorm sedikit lebih buruk di kedua seed (+0,0018 dan +0,0013, rata +0,0015),
jauh di dalam derau. Stabilitas gradien juga sama dengan LayerNorm. Karena kecepatannya pun sama, RMSNorm tidak memberi
untung apa pun di model ini. Kodenya tetap ada di balik flag `norma=rms`, tapi produksi tetap LayerNorm.

Kandidat ketiga, A3, mengganti FFN ReLU dengan SwiGLU: `silu(x·W_gerbang) * (x·W_naik)`, lalu proyeksi keluar. Lebar per
cabang dibuat 948 supaya jumlah parameternya setara ReLU ff1424 (−0,04%). Kedua cabang disimpan sebagai satu matriks, jadi
daftar tensor checkpoint tidak berubah, dan penandanya ada di header. Pretraining memakainya lewat flag `ffn=swiglu`. Jalur
ReLU tetap identik bit dengan produksi. SwiGLU sudah dicek lawan turunan numerik, lawan autograd CPU, dan lawan FP64.
Kecepatannya hampir sama (r = 1,004) dengan tambahan VRAM 48 MiB, jadi A3 juga diuji murni dari mutu belajarnya.

Hasil A3 (30 Des): **kalah, tidak dipakai**. Val loss SwiGLU 3,132 dan 3,157, lawan 2,772 dan 2,775 untuk ReLU (rata
+0,371). Penyebabnya terlihat jelas: training tidak stabil. Norma gradien p99 sekitar 600 (ReLU 51) dan ~6,6% langkah
terpangkas (ReLU 0,01%), pola yang sama dengan baseline yang dilatih di LR 0,0018. Perkalian dua cabang linear membuat
SwiGLU bertingkah seperti LR yang jauh lebih tinggi. SwiGLU di LR lebih rendah belum diuji; itu percobaan terpisah.
Kodenya tetap ada di balik flag `ffn=swiglu`, tapi produksi tetap ReLU.

Kandidat keempat, A4, mengganti embedding posisi terlatih dengan RoPE: Q dan K tiap head diputar menurut posisi tokennya,
jadi skor atensi hanya bergantung pada jarak antar-token. Dengan d_head 89, 88 kolom diputar dan satu kolom dibiarkan.
Embedding posisi tetap ada di checkpoint tapi berisi nol dan tidak dilatih (22.784 parameter terlatih hilang, −0,25%,
sengaja tidak diganti supaya RoPE tidak mendapat keuntungan tambahan). Pretraining memakainya lewat flag `posisi=rope`.
Jalur embedding posisi tetap identik bit dengan produksi. RoPE sudah dicek lawan turunan numerik, lawan autograd CPU, dan
lawan FP64. Kecepatannya hampir sama (r = 1,007) tanpa tambahan VRAM.

Hasil A4 (31 Des): **kalah, tidak dipakai**. Val loss RoPE 2,820 dan 2,827, lawan 2,772 dan 2,775 untuk embedding posisi
(rata +0,050, ambang 0,010). Berbeda dengan SwiGLU, training-nya stabil (gradien setara baseline), tetapi loss latihan juga
~0,05 lebih buruk: RoPE belajar lebih lambat di model ini. Di uji kecil (korpus kecil) RoPE justru lebih baik; sebab
perbedaan itu belum diketahui. Kodenya tetap ada di balik flag `posisi=rope`, tapi produksi tetap embedding posisi.

Kandidat kelima, A5, mengganti Adam dengan Muon untuk matriks blok (W_q, W_k, W_v, W_o, W_ff1, W_ff2). Muon mengambil
momentum gradien lalu "meratakannya" dengan 5 iterasi Newton-Schulz, sehingga semua arah pembaruan berbobot setara.
Embedding, LayerNorm dan bias tetap memakai Adam. Skala pembaruannya mengikuti Moonlight, sehingga LR 0,0012 dan weight
decay 0,01 dipakai ulang tanpa disetel. Perkalian matriks Newton-Schulz berjalan di tensor core FP16. Ini aman karena
masukannya sudah dinormalisasi, dan hasilnya cocok dengan rujukan CPU double sampai galat 1,5e-3. Pretraining memakainya
lewat flag `opt=muon`. Di model ini Muon mahal: satu langkah 1,47x lebih lama dari Adam, karena batch kita kecil (1.024 token
per langkah). Karena itu A5 diuji pada waktu GPU yang sama, yaitu Muon hanya mendapat 68% data epoch. Di uji kecil, Muon jauh
lebih baik (val 3,705 lawan 3,93 untuk Adam, pada jumlah langkah sama).

Hasil A5 (31 Des): seri, tidak dipakai. Pada waktu GPU yang sama, Muon sedikit lebih buruk dari Adam: val 2,7856 dan
2,7789 lawan 2,7723 dan 2,7747 (selisih +0,013 dan +0,004, rata-rata +0,009, di bawah ambang 0,010). Training stabil
(gradien p99 63, dipangkas 0,04%). Keunggulan Muon per langkah di uji kecil tidak cukup menutup langkahnya yang 1,47x lebih
mahal. Kodenya tetap ada di balik flag `opt=muon`, tapi produksi tetap Adam. Satu run info dengan jumlah token yang sama
(di luar putusan, satu seed) menunjukkan Muon jauh lebih untung per token: val 2,7295 lawan 2,7723 (−0,043, sekitar sepuluh
kali simpangan antar-seed). Jadi yang kalah bukan algoritmanya, tapi biaya Newton-Schulz di batch kecil kita. Taksiran
kasar dari dua titik: Muon menang dengan margin bila langkahnya ≤ ~1,23x Adam (kini 1,47x).

Optimasi kernel Muon (1 Jan 2027, algoritma sama). Biaya optimizer Muon per langkah turun dari 10,8 ke ~5,5 ms. Langkah
Muon kini 1,245x Adam, dari 1,49x (diukur bergantian dalam satu sesi dengan exe lama). Yang paling berpengaruh:
- normalisasi tadinya membagi dalam double per elemen (2,0 ms), padahal FP64 di GPU ini sangat lambat;
- matmul Newton-Schulz kini kernel sendiri yang menyimpan operandnya FP16 dan menyelesaikan penjumlahan di epilognya;
- matriks hasil kali yang simetris cukup dihitung separuh;
- W_ff2 yang ditranspos disalin per ubin sehingga baca/tulisnya menyatu.

Ketelitian tetap: galat lawan rujukan CPU double 1,33e-3 (dulu 1,55e-3), dan uji kecil jatuh di pita yang sama. Langkah
training kita terikat daya 80 W, jadi yang menolong adalah mengurangi kerja dan lalu lintas memori; menjalankan dua
kelompok matriks bersamaan malah lebih lambat.

Hasil A5b (1 Jan 2027): Muon menang pada waktu GPU setara. Dengan kernel baru, Muon mendapat 80,3% data epoch (fraksi
1/1,245) dan mencapai val 2,7550 dan 2,7563 lawan Adam 2,7723 dan 2,7747. Selisihnya −0,017 dan −0,018 (rata-rata
−0,018, melewati ambang 0,010, kedua seed membaik). Training stabil (gradien p99 62, dipangkas 0,03%). Waktu epoch nyata
menunjukkan langkah Muon ~1,19-1,23x Adam, jadi fraksi 0,803 tidak memberi Muon keuntungan waktu. Algoritmanya sama
dengan A5 yang seri; yang berubah hanya biaya Newton-Schulz. Sesuai pra-registrasi, Muon belum masuk produksi sebelum
cek skala di d232 dan run penuh. Di d232 langkah Muon hanya 1,174x Adam, jadi cek skalanya memberi Muon 85,2% data
epoch.

Cek skala d232 (1 Jan 2027): seri. Muon 2,8645 dan 2,8705 lawan Adam 2,8751 dan 2,8754 (−0,011 dan −0,005, rata-rata
−0,008, di bawah ambang 0,010). Kedua seed tetap membaik, jadi arahnya sama dengan d356, tapi untungnya kira-kira separuh.
Karena konfirmasi skala tidak tercapai, produksi tetap Adam; Muon tetap tersedia lewat `opt=muon`. A5 ditutup. Karena
untungnya membesar dari d232 ke d356, Muon layak diuji lagi kalau model diperbesar.

Kemajuan langkah 2: kernel matmul baru sudah lolos uji ketepatan (galat ≤ 1,6e-6) dan memangkas waktu per langkah
53 → 44 ms (1,21×). Profil sesudahnya: kepala keluaran 31% waktu, matmul blok ~57%, atensi ~10%, Adam ~12%.
Penyimpanan float untuk bobot induk, state optimizer, embedding, dan aliran residual (sakelar `-DGK_SIMPAN_F32`) juga
sudah ditulis: VRAM training turun 1.026 → 716 MiB (−30%) dengan loss uji kecil yang sama (val 3,925 di kedua mode). Format
checkpoint tidak berubah. Kepala keluaran kini juga lewat kernel matmul baru. Adam kini satu kernel dengan aritmetika float
(dulu double, 5,8 → 0,85 ms). Sinkronisasi CPU–GPU per langkah juga dipangkas: skala gradien dan faktor clip diterapkan
langsung di Adam, loss dan norma gradien ditampung di GPU dan dibaca sekali per epoch. Paket langkah 2 kini lengkap:
**52 → 35 ms per langkah (1,51×) dan VRAM 1.026 → 734 MiB (−29%)**, galat gradien tetap sekitar 1e-6.

**Langkah 2 lolos validasi penuh (24 Des 2026) dan kini produksi** (exe `1d6a515-p1`). Resep L4 d356 diulang persis, dan semua
ukuran berada dalam ±0,010 dari engine df64 maupun FP32: val pretraining 2,9231 / 2,8122 / 2,6833 / 2,6125, val SFT 1,9035,
set kontrol 1,9429 (df64 1,9400, FP32 1,9425). Di run sungguhan satu epoch pretraining kini sekitar 3.800–4.000 detik
(sebelumnya sekitar 6.000), SFT 3,2 jam. Total sejak awal optimasi: sekitar 3× lebih cepat dan memori training
32 → 16 byte per parameter.

Studi langkah 3 (25 Des 2026, tanpa training, kuantisasi disimulasikan lalu diskor di set kontrol): model juara bisa disimpan
**INT8 di 1 byte per parameter (9 MB) tanpa kerugian** (loss −0,0003), atau **campuran 8/4-bit di 0,65 byte per parameter
(5,8 MB) dengan loss +0,005**, 12× lebih kecil dari 72 MB. 4-bit seragam gagal (+0,048). Yang paling sensitif adalah embedding
posisi dan token yang sering muncul (1.575 token menutup 95% kemunculan), jadi keduanya tetap 8-bit, sedangkan token langka dan
sebagian besar matriks blok tahan 4-bit. Format campuran masih perlu uji bicara sebelum dipakai. Inferensi CPU yang memegang
bobot 8/4-bit di memori sudah ada (`generate_ringan` mode `q`): bobot 9,1 MB (INT8) atau 6,4 MB (campuran), RAM proses
22 / 17 MB, dan teksnya identik bit dengan model yang didekuantisasi penuh.

Paket 2 (25 Des 2026) memangkas lagi waktu dan memori tanpa mengubah numerik: hasilnya identik bit dengan paket 1 (272 dari
320 tensor gradien identik, sama persis dengan dua run paket 1 yang dibandingkan satu sama lain; sisanya memakai penjumlahan atomik
sejak dulu). Uji pendek dengan program sungguhan memberi angka loss, skor, dan akurasi DPO yang sama. **Langkah training 34,5 →
24,4 ms dan VRAM 624 → 440 MiB.** Sejak 25 Des malam produksi juga menyimpan parsial split-K sebagai float
(`-DGK_PARSIAL_F32`, tetap identik bit): −1,1 ms dan −26 MiB lagi, jadi sekitar 22,9 ms dan 414 MiB. Paket 3 (ditambah LayerNorm float, mengubah numerik, ~21,8 ms per langkah) lolos
run validasi penuh 26 Des: **SETARA** dengan acuan FP64 dan p1 (val pretraining 2,6084 vs 2,6116/2,6125, val SFT 1,9040 vs 1,9046/1,9035,
set kontrol t4 1,9415 vs 1,9400/1,9429; semua selisih jauh di bawah batas ±0,010 yang dipra-registrasi), sehingga **paket 3 menjadi produksi sejak 26 Des**. Paket 4 (26 Des): alat
`engine_gpu/sapu_mm.cu` merekam ke-75 panggilan matmul satu langkah, lalu menguji ulang tiap bentuk dengan semua ukuran ubin
dan pembagian split-K. Pilihan tercepat ditulis ke tabel tetap (`-DGK_MM_TABEL`, `engine_gpu/gpu_mm_tabel.cuh`). Ganti ubin
dengan S yang sama ternyata **identik bit**, jadi sebagian percepatan bisa dipasang tanpa run validasi (mode `identik`). Supaya mudah pindah GPU, heuristik split-K kini membaca
jumlah SM dari GPU saat program jalan (dulu tertanam 30 SM milik RTX 3060 Laptop; di GPU ini hasilnya identik bit), dan tabel
menyimpan nama serta jumlah SM GPU tempat ia diukur. Di GPU lain tabel diabaikan dengan peringatan. Alur di GPU NVIDIA baru:
build, jalankan `sapu_mm.exe` (sekitar 10 menit), lalu latih. **Hasil di 80 W: tidak dipasang.** Diukur terpisah, tabel memangkas waktu matmul berurutan
2,9% (identik bit) atau 11% (mengubah numerik). Tapi di langkah penuh selisihnya nol: dari 8 pasang bench bergantian,
−0,02 ms (identik) dan +0,12 ms (semua), dengan galat baku ~0,6 ms. Penyebabnya, langkah training di laptop ini **terikat
daya**: GPU menempel di batas 80 W, dan klok SM naik-turun 1.320–1.620 MHz. Kernel yang lebih cepat tapi memakai energi
yang sama hanya membuat GPU menurunkan kloknya. Di mesin ini, percepatan berikutnya harus datang dari **mengurangi
pekerjaan** (byte memori dan operasi lebih sedikit, misalnya BF16 atau algoritma yang lebih hemat), bukan dari menyetel
ulang kernel yang sama. Sisa terbesar: matmul ~75% waktu (matmul besar sudah 5,5 dari 6,4 TFLOPS cuBLAS), sehingga
percepatan besar berikutnya praktis hanya lewat tensor core, yang mengubah numerik dan butuh run validasi tersendiri.
Pengukuran sesudahnya: TF32 hampir tak membantu di bentuk matriks ini (1,0–1,3×). BF16 memangkas langkah 24 → 18 ms (−26%,
prototipe kernel sudah benar), tapi galat gradiennya 4–9% per langkah (FP32: ~0,0001%), jadi baru boleh dipakai sesudah run
validasi penuh. Batch lebih besar hanya menambah 8–12% throughput karena GPU sudah jenuh di batch 16.

Catatan: menurunkan presisi pernah kalah di model 1,1 juta parameter (Agustus 2026). Validasi sekarang di 9 juta
parameter sejauh ini setara, tapi langkah yang menyentuh bobot induk dan embedding tetap diawasi paling ketat.

## Jalur pengembangan

1. **Bahasa** — kepala bahasa yang bisa bercakap dengan wajar di obrolan sehari-hari. *(sedang berjalan)*
2. **Model spesialis** — model kecil yang hanya *mengerjakan* tugasnya (pemrograman, matematika, game, dll.) tanpa
   kemampuan berbahasa. Hasil dan langkahnya dikirim dalam format terstruktur, lalu AliceBrain yang menjelaskannya
   ke pengguna.
3. **Penglihatan** — memahami gambar dan layar. *(tujuan jangka panjang)*
4. **Kendali** — menjalankan aksi di komputer, misalnya menggerakkan kursor. *(tujuan jangka panjang)*

## Build

Langkah lengkap dari build sampai training, inferensi, kuantisasi, dan pindah GPU ada di **[PANDUAN.md](PANDUAN.md)**.

Butuh CUDA Toolkit dan compiler C++17. Jalankan dari root repo:

```
bash build_gpu.sh                                          # Linux (nvcc + g++)
powershell -ExecutionPolicy Bypass -File build_gpu.ps1     # Windows (nvcc + MSVC)
```

Skrip ini membangun `train_gpu_cepat.exe` (pretraining), `latih_sft_gpu.exe` (SFT), `latih_dpo_gpu.exe` (DPO), dan
`skor_sft_gpu.exe` (skor log-prob balasan) dengan flag produksi, lalu menanam hash commit git di tiap exe. Hash itu
dicetak di baris pertama log (`versi exe: <hash>`, akhiran `-dirty` bila ada perubahan yang belum di-commit), jadi setiap
hasil bisa dilacak ke kode persisnya.

Versi Linux juga membangun alat CPU untuk pipa uji (`buat_sft`, `generate_konteks`, `generate_ringan`). Nama keluaran
tetap `*.exe` di kedua sistem supaya skrip Python tidak perlu diubah.

Build produksi memakai paket optimasi 3 (`PRESISI=p3`, bawaan sejak 26 Des; cap versi berakhiran `-p3`): sakelar paket 1
`-DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2`, delapan sakelar paket 2 yang tidak mengubah numerik (termasuk `-DGK_PARSIAL_F32`),
ditambah `-DGK_LN_F32` (statistik LayerNorm float, lolos run validasi penuh). Paket 2 masih bisa dibangun dengan `PRESISI=p2` dan paket 1
dengan `PRESISI=p1`; cap versinya berakhiran `-p2` atau `-p1`. Engine sebelumnya masih bisa dibangun dengan `PRESISI=f32` atau
`PRESISI=df64 bash build_gpu.sh`. Eksperimen A6 (matmul tensor core BF16, butuh GPU Ampere ke atas) dibangun dengan `PRESISI=p3bf16`. Model terkuantisasi ditulis dengan `python kuantisasi_simpan.py tulis <ckpt> <keluar.alq>
i8sc|campuran` dan dijalankan di CPU dengan bobot tetap terkuantisasi lewat `generate_ringan.exe <prompt> <token> <berkas.alq>
<vocab> <suhu> <top_p> <seed> q`. `generate_konteks` dibangun dari sumber yang sama (`generate_ringan.cpp` + argumen ke-9
`[konteks]`), jadi mode `q` juga tersedia di sana.

Resep run ada di `jalankan_*.sh` (Linux) dan `jalankan_*.ps1` (Windows). Uji kesetaraan antar-sistem ada di `build_uji/`,
dan langkah pindah ke Linux di `MIGRASI_LINUX.md`. Data dan checkpoint tidak disertakan di repo ini.
