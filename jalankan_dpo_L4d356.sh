#!/bin/bash
# UJI v51: rantai DPO d464 (DPO2 lalu DPO3) DIULANG PERSIS di L4 d356 (pra-registrasi HASIL_EKSPERIMEN.md "PRA-REGISTRASI v51").
# Data = pasangan berlabel juri yang SAMA (data/dpo2 = DPO1+DPO2, data/dpo3), resep identik jalankan_dpo2/3.ps1 (2 epoch, lr 5e-5,
# batch 16, beta 0,1, alpha 0,05, wd 0, seed 1337). Satu perubahan: model dasar sft_k5_L4d356 (skor acuan dihitung ulang dgn model L4).
# Engine LAMA (exe akar repo, 8a900d2, df64) -- sama keluarga dgn exe Windows yg melatih dpo3_k5_d464.
# PAKAI: bash jalankan_dpo_L4d356.sh   (run tanpa resume tengah; terputus = ulang putaran itu dari awal; putaran selesai dilewati)
set -u
cd "$(dirname "$0")" || exit 1
exec 9> .kunci_dpo_L4d356
flock -n 9 || { echo "sudah berjalan -> batal"; exit 1; }
pgrep -f "train_gpu_opt|latih_sft_opt|train_gpu_cepat|latih_sft_gpu" >/dev/null && { echo "GPU dipakai training lain -> batal"; exit 1; }
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="DPO L4 d356" "$@"; }
R=data/dpo_L4
latih() {  # $1 awal  $2 keluar  $3 folder data  $4 awalan ref  $5 log
    grep -qsF "=== DPO selesai ===" "$5" && { echo "lewati: $2 sudah selesai"; return 0; }
    jaga ./latih_dpo_gpu.exe "$1" "$2" "$3"/dpo_latih_menang.bin "$3"/dpo_latih_kalah.bin "$4"_latih_menang_ref.txt "$4"_latih_kalah_ref.txt \
        "$3"/dpo_val_menang.bin "$3"/dpo_val_kalah.bin "$4"_val_menang_ref.txt "$4"_val_kalah_ref.txt data/dpo/sftval_2000.bin \
        2 0.00005 16 0.1 0.05 0 1337 >> "$5" 2>&1 && grep -qF "=== DPO selesai ===" "$5" || { echo "DPO $2 gagal -- lihat $5"; exit 1; }
}
latih checkpoints/sft_k5_L4d356.bin checkpoints/dpo2_k5_L4d356.bin data/dpo2 $R/r1 log_dpo2_k5_L4d356.txt
if [ ! -s $R/r2_val_kalah_ref.txt ]; then      # acuan putaran 3 = model DPO2 L4 (persis pola d464)
    for x in latih_menang latih_kalah val_menang val_kalah; do
        ./skor_sft_gpu.exe checkpoints/dpo2_k5_L4d356.bin data/dpo3/dpo_$x.bin $R/r2_${x}_ref.txt.tmp && mv $R/r2_${x}_ref.txt.tmp $R/r2_${x}_ref.txt \
            || { echo "skor acuan $x gagal"; exit 1; }
    done
fi
latih checkpoints/dpo2_k5_L4d356.bin checkpoints/dpo3_k5_L4d356.bin data/dpo3 $R/r2 log_dpo3_k5_L4d356.txt
echo "SELESAI: checkpoints/dpo3_k5_L4d356.bin -> python uji_v51.py siapkan D (lalu B)"
