# DPO PUTARAN 3 -- ITERATIF (24 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "DPO PUTARAN 3".
# Awal & ACUAN = dpo2_k5_d464; data = HANYA pasangan DPO3 (kolam DPO2, label gabungan murni A+C); resep identik -> dpo3_k5_d464.bin.
# Sesudahnya: python uji_v46.py (set uji BARU t5) -- DPO3 lawan DPO2, panel v2.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_dpo_gpu.exe" `
    checkpoints/dpo2_k5_d464.bin `
    checkpoints/dpo3_k5_d464.bin `
    data/dpo3/dpo_latih_menang.bin data/dpo3/dpo_latih_kalah.bin `
    data/dpo3/dpo_latih_menang_ref.txt data/dpo3/dpo_latih_kalah_ref.txt `
    data/dpo3/dpo_val_menang.bin data/dpo3/dpo_val_kalah.bin `
    data/dpo3/dpo_val_menang_ref.txt data/dpo3/dpo_val_kalah_ref.txt `
    data/dpo/sftval_2000.bin `
    2 `
    0.00005 `
    16 `
    0.1 `
    0.05 `
    0 `
    1337 >> log_dpo3_k5_d464.txt 2>&1
