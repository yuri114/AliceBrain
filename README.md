# AliceBrain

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
| Arsitektur | Transformer decoder Pre-LN, 2 lapis, 4 head, weight tying, konteks 64 token |
| Tokenizer | BPE byte-level, 8.000 token (`tokenizer/`) |
| Engine CPU | autograd tensor + OpenMP, format checkpoint (`engine/`) |
| Engine GPU | CUDA full-residency, matmul df64 (presisi ~double di unit FP32), batching paralel (`engine_gpu/`) |
| Optimizer | AdamW + cosine decay, warmup, gradient clipping |
| Tahap latih | pretraining → SFT (loss hanya balasan) → DPO iteratif |
| Pemilihan balasan | kolam 8 calon (nucleus) + MMI (`pilih_mmi.py`) |
| Korpus | ~113 juta token dialog sintetis berbahasa Indonesia |

Ukuran model yang sudah dilatih (semua 2 lapis, 4 head, d_ff = 4 × d_model, vocab 8.000):

| Model | d_model | Parameter | Status |
|---|---|---|---|
| d116 | 116 | 1.268.688 | selesai |
| d232 | 232 | 3.175.264 | selesai |
| d464 | 464 | 8.926.080 | selesai, **model terbaik** |
| d696 | 696 | 17.260.448 | sedang dilatih |

## Progres

- **Model terbaik:** d464 (8,9 juta parameter), pretraining → SFT → DPO 3 putaran, + pemilihan MMI.
  Sekitar **56%** balasan dinilai layak (masuk akal dan spesifik) oleh panel juri berpasangan.
- **Yang terbukti menolong:** SFT khusus balasan, kapasitas model (d232 → d464), MMI, dan DPO
  sampai putaran 3. DPO putaran 4 sudah jenuh.
- **Sedang berjalan:** d696 (17,3 juta parameter) untuk menguji apakah kapasitas masih menjadi
  tuas. Run pertama gagal karena attention jenuh akibat inisialisasi; diulang dengan init fan-in.
- **Batas yang diketahui:** pemilih dalam kolam mentok di AUC ~0,6. Hambatan utamanya ada pada
  pemahaman model, bukan pada cara memilih balasan.

## Jalur pengembangan

1. **Bahasa** — kepala bahasa yang bisa bercakap dengan wajar di obrolan sehari-hari. *(sedang berjalan)*
2. **Model spesialis** — model kecil yang hanya *mengerjakan* tugasnya (pemrograman, matematika, game, dll.) tanpa
   kemampuan berbahasa. Hasil dan langkahnya dikirim dalam format terstruktur, lalu AliceBrain yang menjelaskannya
   ke pengguna.
3. **Penglihatan** — memahami gambar dan layar. *(tujuan jangka panjang)*
4. **Kendali** — menjalankan aksi di komputer, misalnya menggerakkan kursor. *(tujuan jangka panjang)*

## Build

Butuh CUDA Toolkit + MSVC (host compiler `nvcc` di Windows). Jalankan dari root repo:

```
powershell -ExecutionPolicy Bypass -File build_gpu.ps1
```

Skrip ini membangun `train_gpu_cepat.exe` (pretraining), `latih_sft_gpu.exe` (SFT), `latih_dpo_gpu.exe` (DPO), dan
`skor_sft_gpu.exe` (skor log-prob balasan) dengan flag produksi, lalu menanam hash commit git di tiap exe. Hash itu
dicetak di baris pertama log (`versi exe: <hash>`, akhiran `-dirty` bila ada perubahan yang belum di-commit), jadi setiap
hasil bisa dilacak ke kode persisnya.

Resep tiap run ada di `jalankan_*.ps1`. Data dan checkpoint tidak disertakan di repo ini.
