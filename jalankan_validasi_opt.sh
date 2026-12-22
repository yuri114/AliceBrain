#!/bin/bash
# VALIDASI ENGINE TEROPTIMASI (22 Des 2026; pra-registrasi HASIL_EKSPERIMEN.md "VALIDASI OPTIMASI ENGINE").
# Resep k5_L4d356 PERSIS (jalankan_k5_L4d356.ps1: init lama, k5, 4 epoch, lr 1,2e-3, batch 16, seed 1337, wd 0,01, lalu SFT
# sft_k5 1 epoch lr 3e-4), SATU perubahan: exe teroptimasi (matmul blok & kepala FP32, gabung Q/K/V; build_uji/opt/*_opt.exe).
# Acuan Windows: val epoch 2,9268 / 2,8042 / 2,6863 / 2,6116; SFT val 1,9046; set kontrol t4 1,9400. SETARA bila semua |beda| <= 0,010.
# PAKAI: bash jalankan_validasi_opt.sh     JEDA: Ctrl+C atau pkill -f k5_L4d356_opt (aman kapan pun)     LANJUT: perintah yang sama.
set -u
cd "$(dirname "$0")" || exit 1
exec 9> .kunci_validasi_opt
flock -n 9 || { echo "sudah berjalan di proses lain -> batal"; exit 1; }
LP=log_k5_L4d356_opt.txt; LS=log_sft_k5_L4d356_opt.txt; X=build_uji/opt
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="validasi engine teroptimasi" "$@"; }
if ! grep -qsF "=== Selesai ===" "$LP"; then
    jaga $X/train_gpu_opt.exe 1337 checkpoints/k5_L4d356_opt.bin adam_cosine 0.01 4 1.0 64 1.0 0 356 1424 \
        data/pretrain_dialog_colab5.txt data/pretrain_dialog_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 \
        >> "$LP" 2>&1 || { echo "pretraining berhenti (kode $?) -- lihat $LP; jalankan lagi utk melanjutkan"; exit 1; }
fi
grep -qF "=== Selesai ===" "$LP" || { echo "pretraining belum selesai"; exit 1; }
if ! grep -qsF "=== SFT selesai ===" "$LS"; then
    jaga $X/latih_sft_opt.exe checkpoints/k5_L4d356_opt.bin checkpoints/sft_k5_L4d356_opt.bin \
        data/sft_k5_train.bin data/sft_k5_val.bin 1 0.0003 16 0.01 1337 >> "$LS" 2>&1 \
        || { echo "SFT berhenti (kode $?) -- lihat $LS; jalankan lagi utk melanjutkan"; exit 1; }
fi
echo "SELESAI: checkpoints/sft_k5_L4d356_opt.bin -> ukur set kontrol"
