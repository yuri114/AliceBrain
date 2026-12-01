# REWARD MODEL GENERATIF RM1 (30 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "REWARD MODEL GENERATIF (RM1)".
# SFT "<pesan> || <balasan>" -> "ya"/"tidak" dari label akhir A+C putaran 1-4; awal sft_k5_d464; checkpoint = dev loss terendah.
# Sesudahnya: python ukur_rm1.py (gerbang di split UJI, dibuka sekali).
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu_v2.exe" `
    checkpoints/sft_k5_d464.bin `
    checkpoints/rm1_k5_d464.bin `
    data/rm/latih.bin `
    data/rm/dev.bin `
    3 `
    0.0001 `
    16 `
    0.01 `
    1337 >> log_rm1_k5_d464.txt 2>&1
