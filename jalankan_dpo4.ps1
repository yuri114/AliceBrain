# DPO PUTARAN 4 -- ITERATIF + PENAHAN KEFASIHAN (30 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "DPO PUTARAN 4".
# Awal & ACUAN = dpo3_k5_d464; data = HANYA pasangan DPO4 (kolam DPO3, label gabungan murni A+C).
# SATU-SATUNYA perubahan resep: alpha (bobot nll_menang) 0,05 -> 0,2 -> dpo4_k5_d464.bin.
# Sesudahnya: python uji_v47.py (set uji BARU t5) -- DPO4 lawan DPO3, panel v2 + loss set kontrol.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_dpo_gpu.exe" `
    checkpoints/dpo3_k5_d464.bin `
    checkpoints/dpo4_k5_d464.bin `
    data/dpo4/dpo_latih_menang.bin data/dpo4/dpo_latih_kalah.bin `
    data/dpo4/dpo_latih_menang_ref.txt data/dpo4/dpo_latih_kalah_ref.txt `
    data/dpo4/dpo_val_menang.bin data/dpo4/dpo_val_kalah.bin `
    data/dpo4/dpo_val_menang_ref.txt data/dpo4/dpo_val_kalah_ref.txt `
    data/dpo/sftval_2000.bin `
    2 `
    0.00005 `
    16 `
    0.1 `
    0.2 `
    0 `
    1337 >> log_dpo4_k5_d464.txt 2>&1
