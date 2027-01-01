# Panduan penggunaan AliceBrain

[📖 Ringkasan](README.md) &nbsp;|&nbsp; **📘 Panduan**

---

Panduan ini menjelaskan cara membangun, melatih, dan menjalankan AliceBrain dari nol, termasuk cara menyetel kecepatannya
di GPU lain. Latar belakang proyek dan hasil eksperimen ada di [README.md](README.md).

> **Data dan checkpoint tidak disertakan di repo ini.** Kamu perlu menyiapkan korpus teks sendiri (langkah 3).

## Daftar isi

1. [Kebutuhan](#1-kebutuhan)
2. [Build](#2-build)
3. [Menyiapkan data dan vocab](#3-menyiapkan-data-dan-vocab)
4. [Pretraining](#4-pretraining)
5. [SFT (fine-tuning percakapan)](#5-sft-fine-tuning-percakapan)
6. [DPO (penyelarasan preferensi)](#6-dpo-penyelarasan-preferensi)
7. [Menskor balasan](#7-menskor-balasan)
8. [Menjalankan model (inferensi CPU)](#8-menjalankan-model-inferensi-cpu)
9. [Kuantisasi (model 8-bit / campuran)](#9-kuantisasi-model-8-bit--campuran)
10. [Pindah GPU dan menyetel kecepatan](#10-pindah-gpu-dan-menyetel-kecepatan)
11. [Uji kebenaran](#11-uji-kebenaran)
12. [Pemecahan masalah](#12-pemecahan-masalah)

---

## 1. Kebutuhan

| Komponen | Keterangan |
|---|---|
| GPU | NVIDIA yang didukung CUDA Toolkit terpasang. Dikembangkan di RTX 3060 Laptop (6 GB, 30 SM). Model L4 d356 butuh ~0,6 GB VRAM saat training. |
| CUDA Toolkit | `nvcc` di PATH. Diuji dengan CUDA 13.5. |
| Compiler C++ | Linux: `g++` dengan C++17 dan OpenMP. Windows: MSVC (Visual Studio Build Tools). |
| Python 3 + numpy | Hanya untuk alat kuantisasi (langkah 9). |
| GPU non-NVIDIA | **Tidak didukung.** Engine ditulis dalam CUDA. Inferensi CPU (langkah 8) tetap jalan di komputer mana pun. |

## 2. Build

Jalankan dari root repo:

```bash
bash build_gpu.sh                                          # Linux, keluaran di folder ini
bash build_gpu.sh build_saya                               # Linux, keluaran di folder build_saya/
powershell -ExecutionPolicy Bypass -File build_gpu.ps1     # Windows (program GPU)
powershell -ExecutionPolicy Bypass -File build_msvc.ps1    # Windows (alat CPU)
```

Program yang dihasilkan (nama berakhiran `.exe` di kedua sistem supaya skrip tidak perlu diubah):

| Program | Fungsi |
|---|---|
| `train_gpu_cepat.exe` | pretraining |
| `latih_sft_gpu.exe` | SFT |
| `latih_dpo_gpu.exe` | DPO |
| `skor_sft_gpu.exe`, `skor_sft_gpu_batch.exe` | skor log-prob balasan |
| `buat_sft.exe` | mengubah pasangan TSV jadi biner SFT (CPU) |
| `generate_ringan.exe`, `generate_konteks.exe` | membangkitkan teks di CPU |

Opsi build (variabel lingkungan, Linux):

| Opsi | Arti |
|---|---|
| `PRESISI=p3` | **bawaan**, paket optimasi produksi. Pilihan lain: `p2`, `p1`, `f32`, `df64` (engine lama, paling lambat, acuan numerik), dan `p3bf16` (eksperimen A6: matmul besar lewat tensor core BF16, mengubah numerik, hanya GPU RTX 30xx ke atas). |
| `TABEL=1` | memakai tabel matmul hasil `sapu_mm.exe` (lihat langkah 10). Cap versi diberi akhiran `-tabel`. |
| `ALAT=1` | ikut membangun alat ukur: `sapu_mm.exe`, `bench_langkah.exe`, `uji_presisi.exe`, `latih_vocab.exe`. |

Contoh: `ALAT=1 bash build_gpu.sh`.

Setiap program mencetak `versi exe: <hash>` di baris pertama log. Hash itu commit git saat build, ditambah `-dirty` bila
ada perubahan yang belum di-commit, lalu nama paket presisi. Dengan begitu setiap hasil bisa dilacak ke kode persisnya.

## 3. Menyiapkan data dan vocab

**Korpus.** Dua berkas teks UTF-8: satu untuk training, satu untuk validasi. Pisahkan sendiri dan jangan sampai ada baris
yang sama di keduanya.

**Vocab BPE.** Latih sekali dari korpus training:

```bash
./latih_vocab.exe data/korpus_train.txt 8000 data/vocab.bpe      # ALAT=1 saat build, atau:
g++ -O2 -std=c++17 tokenizer/latih_vocab.cpp -o latih_vocab.exe
```

Argumen ke-4 opsional membatasi berapa byte korpus yang dipakai untuk melatih vocab. Vocab yang berbeda membuat
perplexity antar-model **tidak sebanding**; bandingkan dengan bit per byte bila vocab-nya beda.

**Cache token.** Saat pertama kali dipakai, korpus ditokenisasi dan disimpan sebagai `<berkas>.tok` di sebelahnya.
Run berikutnya langsung memakai cache itu. Hapus `.tok` bila korpus atau vocab-nya diganti.

## 4. Pretraining

Contoh resep model produksi (L4 d356, 9 juta parameter, 4 epoch):

```bash
./train_gpu_cepat.exe 1337 checkpoints/model_saya.bin adam_cosine 0.01 4 1.0 64 1.0 0 356 1424 \
    data/korpus_train.txt data/korpus_val.txt 4 1 0.02 0.0012 data/vocab.bpe 4 - 16
```

Arti argumen (urut):

| # | Contoh | Arti |
|---|---|---|
| 1 | `1337` | seed |
| 2 | `checkpoints/model_saya.bin` | checkpoint keluaran |
| 3 | `adam_cosine` | resep optimizer (Adam + jadwal cosine) |
| 4 | `0.01` | weight decay |
| 5 | `4` | jumlah epoch |
| 6 | `1.0` | skala LR untuk ronde lanjutan (biarkan 1.0) |
| 7 | `64` | panjang konteks (token) |
| 8 | `1.0` | biarkan 1.0. Hanya berlaku di mode lama tanpa berkas validasi terpisah; untuk memakai sebagian data, pakai flag `fraksi=<f>` |
| 9 | `0` | korpus tambahan (MB), biarkan 0 |
| 10 | `356` | d_model |
| 11 | `1424` | d_ff (biasanya 4 × d_model) |
| 12, 13 | | berkas korpus training dan validasi |
| 14 | `4` | jumlah layer |
| 15, 16 | `1 0.02` | siklus maksimum dan ambang saturasi (biarkan) |
| 17 | `0.0012` | learning rate puncak |
| 18 | `data/vocab.bpe` | vocab |
| 19 | `4` | kedalaman awal; samakan dengan argumen 14 agar langsung melatih semua layer |
| 20 | `-` | offset chunk: `-` tetap, `offset_acak` acak per epoch |
| 21 | `16` | batch (chunk per langkah, 1–256) |
| 22+ | | flag opsional: `init_fanin`, `clip=<x>`, `fraksi=<f>` (pakai f bagian data training, diambil rata dari seluruh korpus supaya campuran sumbernya tetap; validasi tidak terpengaruh), `norma=rms` (eksperimen: RMSNorm alih-alih LayerNorm, lihat catatan di bawah), `ffn=swiglu` (eksperimen: FFN SwiGLU alih-alih ReLU, lihat catatan di bawah), `posisi=rope` (eksperimen: RoPE alih-alih embedding posisi, lihat catatan di bawah), `opt=muon` (eksperimen: optimizer Muon untuk matriks blok, lihat catatan di bawah) |

**Catatan `norma=rms` (eksperimen A2).** Model baru dibuat dengan RMSNorm, dan penandanya ikut tersimpan di header checkpoint.
Melanjutkan training wajib memakai flag yang sama dengan checkpoint-nya. Program pretraining, SFT, DPO dan skor bisa memuat
checkpoint RMSNorm. `generate_ringan` dan skrip kuantisasi untuk sementara menolaknya dengan pesan jelas. Exe lama (sebelum
27 Des 2026) juga menolaknya, bukan salah membaca.

**Catatan `ffn=swiglu` (eksperimen A3).** FFN memakai SwiGLU: `silu(x·W_gerbang) * (x·W_naik)`, lalu W_ff2. Dengan flag
ini, argumen d_ff (ke-11) berarti lebar F per cabang, dan W_ff1 menyimpan kedua cabang sebagai satu matriks d × 2F. Supaya
jumlah parameternya setara ReLU ff1424 di d356, pakai F 948. Penandanya ikut tersimpan di header checkpoint, dan
melanjutkan training wajib memakai flag yang sama. Untuk sementara hanya pretraining yang memuatnya. SFT, DPO, skor,
`generate_ringan` dan skrip kuantisasi menolaknya dengan pesan jelas, begitu juga exe lama (sebelum 30 Des 2026).

**Catatan `posisi=rope` (eksperimen A4).** Posisi token diberikan lewat RoPE: Q dan K tiap head diputar sesuai posisinya,
sehingga skor atensi hanya bergantung pada jarak antar-token. Dengan d_head 89, 88 kolom pertama diputar dan kolom
terakhir dibiarkan. Embedding posisi terlatih tidak dipakai lagi. Tensornya tetap ada di checkpoint supaya formatnya sama,
tapi isinya nol dan tidak ikut dilatih. Penandanya ikut tersimpan di header checkpoint, dan melanjutkan training wajib
memakai flag yang sama. Untuk sementara hanya pretraining yang memuatnya. SFT, DPO, skor, `generate_ringan` dan skrip
kuantisasi menolaknya dengan pesan jelas, begitu juga exe lama (sebelum 30 Des 2026).

**Catatan `opt=muon` (eksperimen A5).** Matriks blok (W_q, W_k, W_v, W_o, W_ff1, W_ff2) dilatih dengan Muon: arah
pembaruannya diambil dari momentum yang diortogonalkan (5 iterasi Newton-Schulz, di tensor core FP16). Embedding, LayerNorm
dan bias tetap memakai Adam. LR dan weight decay yang sama dengan Adam bisa dipakai langsung. Arsitekturnya tidak berubah,
jadi checkpoint hasilnya bisa dibaca semua alat seperti biasa. Yang berbeda hanya berkas state training: ia menyimpan jenis
optimizer, dan melanjutkan training wajib memakai flag yang sama. Exe lama tidak mengenali berkas state Muon dan akan
mengulang ronde dari awal. Muon hanya ada di build p2/p3 (bawaan), dan satu langkahnya ~1,25x lebih lama dari Adam di L4 d356 (kernel 1 Jan 2027; dulu ~1,5x).

Jumlah head selalu 4, jadi d_model harus habis dibagi 4.

**Keluaran.** `model_saya.bin` (checkpoint terbaik), `model_saya_terakhir.bin`, dan `model_saya_state.bin` (state
optimizer). Model L4 d356: checkpoint 72 MB, state 215 MB.

**Melanjutkan run yang terhenti.** Jalankan lagi perintah yang **sama persis**. Program melanjutkan dari state terakhir,
termasuk dari tengah epoch. Menghentikan run (Ctrl+C) aman kapan saja.

Aturan penting:
- Jangan menjalankan dua proses GPU berat sekaligus.
- Jangan melanjutkan run lintas sistem operasi di tengah epoch. Pengacak bawaan Windows dan Linux berbeda, jadi urutan
  chunk-nya tidak cocok.
- Jangan menilai model dari detik per epoch. Kecepatan laptop sangat bergantung pada daya (lihat langkah 12).

Contoh skrip lengkap ada di `jalankan_*.sh` (Linux) dan `jalankan_*.ps1` (Windows).

## 5. SFT (fine-tuning percakapan)

**Data.** Berkas TSV, satu pasangan per baris: `pesan<TAB>balasan`. Ubah ke biner:

```bash
./buat_sft.exe data/sft_train.tsv data/vocab.bpe data/sft_train.bin
./buat_sft.exe data/sft_val.tsv   data/vocab.bpe data/sft_val.bin
```

Pasangan yang lebih panjang dari jendela konteks (64 token) dilewati dan dihitung. Argumen opsional: daftar baris yang
dilewati, batas jendela (`128` untuk model berkonteks 128), dan mode `konteks` (TSV tiga kolom
`konteks<TAB>pesan<TAB>balasan`).

**Melatih:**

```bash
./latih_sft_gpu.exe checkpoints/model_saya.bin checkpoints/sft_saya.bin data/sft_train.bin data/sft_val.bin 1 0.0003 16 0.01 1337
```

Argumen: checkpoint awal, keluaran, data train, data val, epoch, LR, batch, lalu opsional weight decay (0.01), seed
(1337), batas jumlah contoh (0 = semua), lambda dan margin (0). Checkpoint keluaran adalah epoch dengan val terbaik.
Run SFT juga bisa dilanjutkan dengan menjalankan ulang perintah yang sama.

## 6. DPO (penyelarasan preferensi)

DPO butuh pasangan balasan "menang" dan "kalah" untuk pesan yang sama, dalam format biner SFT, ditambah skor log-prob
model acuan (dari langkah 7) untuk keduanya:

```
latih_dpo_gpu.exe <ckpt_awal> <keluar.bin> <menang.bin> <kalah.bin> <ref_menang.txt> <ref_kalah.txt>
                  <val_menang.bin> <val_kalah.bin> <ref_val_menang.txt> <ref_val_kalah.txt> <sft_val.bin>
                  <epoch> <lr> <batch_pasangan> <beta> [alpha=0] [wd=0] [seed=1337]
```

Keluarannya `<keluar>_ep<N>.bin` per epoch, dan `<keluar>.bin` untuk epoch dengan akurasi preferensi val tertinggi.
Contoh alur lengkap (skor acuan, lalu DPO) ada di `jalankan_dpo_L4d356.sh`.

## 7. Menskor balasan

```bash
./skor_sft_gpu_batch.exe checkpoints/sft_saya.bin data/sft_val.bin skor.txt        # [batch=64] opsional
```

Tiap baris keluaran berisi jumlah log-prob negatif balasan dan jumlah tokennya. Ini dipakai untuk set kontrol, acuan DPO,
dan pemilihan balasan. `skor_sft_gpu.exe` versi satu-per-satu memberi angka setara.

## 8. Menjalankan model (inferensi CPU)

```bash
./generate_ringan.exe "halo, apa kabar?" 60 checkpoints/sft_saya.bin data/vocab.bpe 0.8 0.9 42 f32
```

Argumen: prompt, jumlah token, checkpoint, vocab, suhu, top_p, seed, mode bobot:

| Mode | Bobot di memori | Keterangan |
|---|---|---|
| `f32` | float (bawaan) | separuh memori `f64`, hampir selalu teks yang sama |
| `f64` | double | hasilnya identik bit dengan alat lama |
| `q` | 8/4-bit | hanya untuk berkas `.alq` (langkah 9), RAM proses ~17–22 MB, teks identik dengan `f64` pada berkas yang sama |

`generate_konteks.exe` sama persis, ditambah argumen ke-9 berupa teks konteks yang diletakkan sebelum prompt.
Jumlah thread mengikuti OpenMP (atur dengan `OMP_NUM_THREADS`).

## 9. Kuantisasi (model 8-bit / campuran)

```bash
python kuantisasi_simpan.py tulis checkpoints/sft_saya.bin model_saya.alq i8sc
python kuantisasi_simpan.py cek   checkpoints/sft_saya.bin model_saya.alq i8sc      # opsional: verifikasi identik bit
```

| Konfigurasi | Ukuran (model 9 jt) | Keterangan |
|---|---|---|
| `i8sc` | ~9 MB (dari 72 MB) | INT8 per kanal, tanpa kerugian terukur. Bisa langsung dipakai. |
| `campuran` | ~5,8 MB | 8/4-bit menurut sensitivitas tiap matriks. Konfigurasinya hasil studi khusus untuk satu model (`kuantisasi_simulasi.py`, butuh data), jadi model lain harus menjalankan studinya sendiri dulu. |
| `f16` | ~18 MB | setengah presisi |

Berkas `.alq` bisa dipakai semua program: program GPU mendekuantisasinya saat muat, `generate_ringan` mode `q`
memakainya tanpa dekuantisasi.

## 10. Pindah GPU dan menyetel kecepatan

Engine jalan **benar** di GPU NVIDIA mana pun tanpa perubahan, dan checkpoint bisa dipindah antar-GPU. Yang perlu
disesuaikan hanya **kecepatan**: pilihan ukuran ubin dan pembagian split-K matmul paling cepat berbeda di tiap GPU.
Heuristik bawaan sudah membaca jumlah SM GPU saat jalan, tapi tabel hasil ukur langsung biasanya lebih cepat.

**Langkah di GPU baru:**

1. **Pastikan GPU berjalan di daya penuh.** Laptop di charger kecil atau baterai menurunkan klok, termasuk klok memori,
   sehingga hasil ukur menyesatkan. Cek saat GPU dibebani:
   ```bash
   nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.mem,power.limit --format=csv
   ```
   `clocks.mem` harus mendekati `clocks.max.mem`.
2. **Bangun alat ukur:** `ALAT=1 bash build_gpu.sh`.
3. **Sapu semua bentuk matmul** (sekitar 10 menit):
   ```bash
   ./sapu_mm.exe 356 1424 4 16 24 engine_gpu/gpu_mm_tabel.cuh 30 identik
   ```
   Argumen: d_model, d_ff, layer, batch, batas ruang parsial split-K (MiB), berkas tabel keluaran, jumlah ulangan, mode.
   Gunakan ukuran model dan batch yang sama dengan yang akan dilatih, karena tabel dicocokkan per bentuk matriks.
   - Mode `identik`: hanya memilih konfigurasi yang hasilnya **identik bit** dengan heuristik. Aman dipakai langsung.
   - Mode `semua`: memilih yang tercepat walau angka berubah di digit kecil (tingkat pembulatan float). Sebelum dipakai
     untuk hasil serius, bandingkan dulu satu run penuh dengan build tanpa tabel.
4. **Bangun dengan tabel:** `TABEL=1 bash build_gpu.sh`.
5. **Pastikan memang lebih cepat:**
   ```bash
   ./bench_langkah.exe 356 1424 4 300 16      # bandingkan build dengan TABEL=1 lawan tanpa tabel, bergantian
   # argumen opsional ke-6 = n_head, ke-7 = rms untuk mengukur model ber-RMSNorm, ke-8 = swiglu (d_ff = F per cabang),
   # ke-9 = rope, ke-10 = muon
   ./bench_langkah.exe 356 948 4 300 16 4 ln swiglu   # contoh: SwiGLU F 948
   ./bench_langkah.exe 356 1424 4 300 16 4 ln relu rope   # contoh: RoPE
   ./bench_langkah.exe 356 1424 4 300 16 4 ln relu emb muon   # contoh: Muon
   ```

Tabel menyimpan nama GPU dan jumlah SM tempat ia diukur. Bila dijalankan di GPU lain, program mencetak peringatan, lalu
memakai heuristik:

```
PERINGATAN: tabel matmul diukur di "<GPU lama>" (N SM), GPU ini "<GPU baru>" (M SM) -> tabel DIABAIKAN, pakai heuristik.
```

Peringatan itu artinya program tetap jalan benar, hanya belum disetel. Ulangi langkah 3–4 di GPU tersebut.

## 11. Uji kebenaran

Setelah mengubah kode engine, periksa bahwa gradiennya tidak berubah:

```bash
./uji_presisi.exe checkpoints/model_saya.bin data/korpus_val.txt.tok g_lama.bin      # dengan build lama
./uji_presisi.exe checkpoints/model_saya.bin data/korpus_val.txt.tok g_baru.bin      # dengan build baru
```

```bash
python banding_presisi.py g_lama.bin g_baru.bin
```

Pada engine produksi, 272 dari 320 tensor gradien identik bit antar-run. Sisanya memakai penjumlahan atomik, sehingga
berbeda di digit kecil bahkan antara dua run build yang sama. Jadi "tidak berubah" artinya: 272/320 identik, dan galat
relatif tensor lainnya sekecil perbandingan dua run build lama.

Kalau mengubah kode Muon, bandingkan langkahnya dengan rujukan CPU (dibangun dengan `ALAT=1`):

```bash
./uji_muon.exe            # bawaan L4 d356 ff1424 batch 16
```

Lolos bila galat pembaruan tiap matriks sekitar 1e-3 (wajar untuk FP16) dan parameter non-blok persis sama dengan jalur
Adam (`0 dari ... elemen beda`; program keluar dengan kode 2 bila tidak).

Perubahan yang **mengubah angka** (bukan sekadar mempercepat) di proyek ini selalu divalidasi dengan run penuh
(pretraining + SFT + set kontrol) terhadap hasil lama, dengan batas yang ditetapkan sebelum hasilnya keluar.

## 12. Pemecahan masalah

| Gejala | Penyebab umum | Yang dilakukan |
|---|---|---|
| Training jauh lebih lambat dari biasanya | Laptop di charger kecil atau baterai, atau profil daya hemat | Cek `nvidia-smi -q -d POWER` (Current Power Limit) dan klok memori. Pakai charger penuh dan profil performa. |
| Muncul `PERINGATAN: tabel matmul ...` | Tabel diukur di GPU lain | Normal dan aman. Jalankan `sapu_mm.exe` untuk GPU ini (langkah 10). |
| Cap versi berakhiran `-dirty` | Ada perubahan kode yang belum di-commit saat build | Commit dulu, lalu build ulang, bila hasilnya mau dilacak. |
| Hasil run lanjutan aneh setelah pindah OS | Melanjutkan di tengah epoch lintas Windows/Linux | Mulai epoch itu dari awal di sistem yang sama. |
| Kehabisan VRAM | Model atau batch terlalu besar untuk GPU | Kecilkan batch (argumen 21) atau d_model. |
| `TABEL=1 butuh PRESISI p1, p2 atau p3` | Tabel hanya untuk kernel matmul FP32 baru | Pakai `PRESISI=p3` (bawaan). |
