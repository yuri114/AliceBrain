# AliceBrain

Model bahasa transformer berbahasa Indonesia yang dibangun **dari nol** di C++/CUDA, tanpa framework ML:
autograd sendiri, kernel GPU sendiri, tokenizer BPE sendiri, sampai pretraining, SFT, dan DPO.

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

## Progres

- **Model terbaik:** d464 (8,9 juta parameter), pretraining → SFT → DPO 3 putaran, + pemilihan MMI.
  Sekitar **56%** balasan dinilai layak (masuk akal dan spesifik) oleh panel juri berpasangan.
- **Yang terbukti menolong:** SFT khusus balasan, kapasitas model (d232 → d464), MMI, dan DPO
  sampai putaran 3. DPO putaran 4 sudah jenuh.
- **Sedang berjalan:** d696 (17,3 juta parameter) untuk menguji apakah kapasitas masih menjadi
  tuas. Run pertama gagal karena attention jenuh akibat inisialisasi; diulang dengan init fan-in.
- **Batas yang diketahui:** pemilih dalam kolam mentok di AUC ~0,6. Hambatan utamanya ada pada
  pemahaman model, bukan pada cara memilih balasan.

## Build

Butuh CUDA Toolkit + MSVC (host compiler `nvcc` di Windows). Jalankan dari root repo:

```
nvcc -O2 -std=c++17 engine_gpu/train_gpu.cu      -o train_gpu.exe       # pretraining
nvcc -O2 -std=c++17 engine_gpu/latih_sft_gpu.cu  -o latih_sft_gpu.exe   # SFT
nvcc -O2 -std=c++17 engine_gpu/latih_dpo_gpu.cu  -o latih_dpo_gpu.exe   # DPO
nvcc -O2 -std=c++17 engine_gpu/skor_sft_gpu.cu   -o skor_sft_gpu.exe    # skor log-prob balasan
```

Resep tiap run ada di `jalankan_*.ps1`. Data dan checkpoint tidak disertakan di repo ini.
