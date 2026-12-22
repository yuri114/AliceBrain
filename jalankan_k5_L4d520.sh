#!/bin/bash
# UJI v50: L4 d520 (pra-registrasi HASIL_EKSPERIMEN.md "PRA-REGISTRASI v50", 21 Des 2026). Run besar pertama di Linux.
# SATU perubahan lawan jalankan_k5f_d696.ps1: BENTUK. 4 lapis d520 (4 head, d_head 130, d_ff 2080) = 17.200.240 param
# (-0,35% lawan d696 L2). Sisanya IDENTIK: init_fanin, k5, 4 epoch, lr 8e-4, batch 16, seed 1337, wd 0,01; urutan data =
# Windows (gpu_acak.cuh). SFT sama: sft_k5 1 epoch lr 3e-4.
# PENJAGA epoch 1 (dicek manual): val <= 2,9569 (d696 epoch 1 2,9069 + 0,05) DAN skala QK maks < 3; kalau tidak -> hentikan.
# PAKAI : bash jalankan_k5_L4d520.sh        JEDA: Ctrl+C atau  pkill -f k5_L4d520   (aman kapan pun)
# LANJUT: perintah yang sama. Simpanan tiap 20rb chunk (pretraining) / 5.000 langkah (SFT). Laptop dicegah tidur selama jalan.
set -u
cd "$(dirname "$0")" || exit 1
exec 9> .kunci_k5_L4d520
flock -n 9 || { echo "sudah berjalan di proses lain -> batal"; exit 1; }
LP=log_k5_L4d520.txt; LS=log_sft_k5_L4d520.txt
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="training L4 d520" "$@"; }

if ! grep -qsF "=== Selesai ===" "$LP"; then
    jaga ./train_gpu_cepat.exe 1337 checkpoints/k5_L4d520.bin adam_cosine 0.01 4 1.0 64 1.0 0 520 2080 \
        data/pretrain_dialog_colab5.txt data/pretrain_dialog_val.txt 4 1 0.02 0.0008 data/vocab_cerita.bpe 4 - 16 \
        init_fanin >> "$LP" 2>&1 || { echo "pretraining berhenti (kode $?) -- lihat $LP; jalankan lagi utk melanjutkan"; exit 1; }
fi
grep -qF "=== Selesai ===" "$LP" || { echo "pretraining belum selesai"; exit 1; }
if ! grep -qsF "=== SFT selesai ===" "$LS"; then
    jaga ./latih_sft_gpu.exe checkpoints/k5_L4d520.bin checkpoints/sft_k5_L4d520.bin \
        data/sft_k5_train.bin data/sft_k5_val.bin 1 0.0003 16 0.01 1337 >> "$LS" 2>&1 \
        || { echo "SFT berhenti (kode $?) -- lihat $LS; jalankan lagi utk melanjutkan"; exit 1; }
fi
echo "SELESAI: checkpoints/sft_k5_L4d520.bin"
