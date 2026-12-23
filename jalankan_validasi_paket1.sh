#!/bin/bash
# VALIDASI PAKET 1 OPTIMASI (23 Des 2026; pra-registrasi HASIL_EKSPERIMEN.md "PRA-REGISTRASI VALIDASI PAKET 1").
# Resep k5_L4d356 PERSIS (sama dgn jalankan_validasi_opt.sh: init lama, k5, 4 epoch, lr 1,2e-3, batch 16, seed 1337, wd 0,01, lalu SFT
# sft_k5 1 epoch lr 3e-4), SATU perubahan: exe paket 1 (PRESISI=p1: kernel v2 + simpan float + Adam terlebur + sinkronisasi ditunda).
# Acuan df64 (Windows): val epoch 2,9268 / 2,8042 / 2,6863 / 2,6116; SFT val 1,9046; set kontrol t4 1,9400.
# Acuan f32 (produksi kini): val epoch 2,9236 / 2,8036 / 2,6877 / 2,6145; SFT val 1,9069; set kontrol t4 1,9425.
# SETARA bila semua |beda| <= 0,010 terhadap KEDUA acuan. Set kontrol: python ukur_kontrol_paket1.py (sesudah skrip ini selesai).
# PAKAI (sesudah commit, supaya cap versi bersih):  PRESISI=p1 bash build_gpu.sh build_uji/p1 && bash jalankan_validasi_paket1.sh
# JEDA: Ctrl+C atau pkill -f k5_L4d356_p1 (aman kapan pun)     LANJUT: bash jalankan_validasi_paket1.sh
set -u
cd "$(dirname "$0")" || exit 1
exec 9> .kunci_validasi_paket1
flock -n 9 || { echo "sudah berjalan di proses lain -> batal"; exit 1; }
pgrep -f "train_gpu|latih_sft|latih_dpo" >/dev/null && { echo "GPU dipakai training lain -> batal"; exit 1; }
LP=log_k5_L4d356_p1.txt; LS=log_sft_k5_L4d356_p1.txt; X=build_uji/p1
for e in train_gpu_cepat.exe latih_sft_gpu.exe; do
    [ -x $X/$e ] || { echo "$X/$e belum ada -> PRESISI=p1 bash build_gpu.sh $X"; exit 1; }
done
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="validasi paket 1 optimasi" "$@"; }
if ! grep -qsF "=== Selesai ===" "$LP"; then
    jaga $X/train_gpu_cepat.exe 1337 checkpoints/k5_L4d356_p1.bin adam_cosine 0.01 4 1.0 64 1.0 0 356 1424 \
        data/pretrain_dialog_colab5.txt data/pretrain_dialog_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 \
        >> "$LP" 2>&1 || { echo "pretraining berhenti (kode $?) -- lihat $LP; jalankan lagi utk melanjutkan"; exit 1; }
fi
grep -qF "=== Selesai ===" "$LP" || { echo "pretraining belum selesai"; exit 1; }
if ! grep -qsF "=== SFT selesai ===" "$LS"; then
    jaga $X/latih_sft_gpu.exe checkpoints/k5_L4d356_p1.bin checkpoints/sft_k5_L4d356_p1.bin \
        data/sft_k5_train.bin data/sft_k5_val.bin 1 0.0003 16 0.01 1337 >> "$LS" 2>&1 \
        || { echo "SFT berhenti (kode $?) -- lihat $LS; jalankan lagi utk melanjutkan"; exit 1; }
fi
echo "SELESAI: checkpoints/sft_k5_L4d356_p1.bin -> python ukur_kontrol_paket1.py"
