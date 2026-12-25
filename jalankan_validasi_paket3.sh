#!/bin/bash
# VALIDASI PAKET 3 OPTIMASI (25 Des 2026; pra-registrasi HASIL_EKSPERIMEN.md "PRA-REGISTRASI VALIDASI PAKET 3").
# Resep k5_L4d356 PERSIS (= validasi paket 1: init lama, k5, 4 epoch, lr 1,2e-3, batch 16, seed 1337, wd 0,01, lalu SFT sft_k5 1 epoch
# lr 3e-4), SATU perubahan: exe paket 3 (PRESISI=p3 = p2 + GK_PARSIAL_F32 [identik bit] + GK_LN_F32 [UBAH NUMERIK: LayerNorm float]).
# Acuan df64: val epoch 2,9268 / 2,8042 / 2,6863 / 2,6116; SFT val 1,9046; set kontrol t4 1,9400.
# Acuan p1 (= numerik produksi p2): val epoch 2,9231 / 2,8122 / 2,6833 / 2,6125; SFT val 1,9035; set kontrol t4 1,9429.
# SETARA bila semua |beda| <= 0,010 terhadap KEDUA acuan. Set kontrol: python ukur_kontrol_paket3.py (sesudah skrip ini selesai).
# PAKAI (sesudah commit, supaya cap versi bersih):  PRESISI=p3 bash build_gpu.sh build_uji/p3 && bash jalankan_validasi_paket3.sh
# JEDA: Ctrl+C atau pkill -f k5_L4d356_p3 (aman kapan pun)     LANJUT: bash jalankan_validasi_paket3.sh
set -u
cd "$(dirname "$0")" || exit 1
exec 9> .kunci_validasi_paket3
flock -n 9 || { echo "sudah berjalan di proses lain -> batal"; exit 1; }
pgrep -f "train_gpu|latih_sft|latih_dpo" >/dev/null && { echo "GPU dipakai training lain -> batal"; exit 1; }
LP=log_k5_L4d356_p3.txt; LS=log_sft_k5_L4d356_p3.txt; X=build_uji/p3
for e in train_gpu_cepat.exe latih_sft_gpu.exe; do
    [ -x $X/$e ] || { echo "$X/$e belum ada -> PRESISI=p3 bash build_gpu.sh $X"; exit 1; }
done
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="validasi paket 3 optimasi" "$@"; }
if ! grep -qsF "=== Selesai ===" "$LP"; then
    jaga $X/train_gpu_cepat.exe 1337 checkpoints/k5_L4d356_p3.bin adam_cosine 0.01 4 1.0 64 1.0 0 356 1424 \
        data/pretrain_dialog_colab5.txt data/pretrain_dialog_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 \
        >> "$LP" 2>&1 || { echo "pretraining berhenti (kode $?) -- lihat $LP; jalankan lagi utk melanjutkan"; exit 1; }
fi
grep -qF "=== Selesai ===" "$LP" || { echo "pretraining belum selesai"; exit 1; }
if ! grep -qsF "=== SFT selesai ===" "$LS"; then
    jaga $X/latih_sft_gpu.exe checkpoints/k5_L4d356_p3.bin checkpoints/sft_k5_L4d356_p3.bin \
        data/sft_k5_train.bin data/sft_k5_val.bin 1 0.0003 16 0.01 1337 >> "$LS" 2>&1 \
        || { echo "SFT berhenti (kode $?) -- lihat $LS; jalankan lagi utk melanjutkan"; exit 1; }
fi
echo "SELESAI: checkpoints/sft_k5_L4d356_p3.bin -> python ukur_kontrol_paket3.py"
