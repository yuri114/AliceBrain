# PERAS d464 -- B5: PRETRAINING LANJUTAN +2 epoch dari k5_d464 (20 Nov 2026, keputusan user: peras d464 sebelum d696).
# Bobot k5_d464 disalin ke nama baru k5x_d464 TANPA state -> trainer memuat bobot, Adam & jadwal cosine baru 2 epoch.
# lr puncak 6e-4 (separuh lr asli 1,2e-3: bobot sudah terlatih, puncak penuh berisiko merusak). Resep lain identik k5_d464 kecuali seed 1338 (urutan chunk beda dari run asli).
# TAHAP 1 saja (pretraining). SFT (tahap 2) HANYA bila gerbang loss lolos: python ukur_peras.py b5
# JEDA: aman kapan pun; jalankan ulang perintah SAMA (salinan awal tidak diulang bila k5x sudah ada).
Set-Location "D:\Project Pribadi\AliceBrain"
if (-not (Test-Path checkpoints/k5x_d464.bin)) {
    Copy-Item checkpoints/k5_d464_terakhir.bin checkpoints/k5x_d464.bin
    Copy-Item checkpoints/k5_d464_terakhir.bin checkpoints/k5x_d464_terakhir.bin
}
& ".\train_gpu_cepat.exe" `
    1338 `
    checkpoints/k5x_d464.bin `
    adam_cosine `
    0.01 `
    2 `
    1.0 `
    64 `
    1.0 `
    0 `
    464 `
    1856 `
    data/pretrain_dialog_colab5.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    0.0006 `
    data/vocab_cerita.bpe `
    2 `
    - `
    16 >> log_k5x_d464.txt 2>&1
