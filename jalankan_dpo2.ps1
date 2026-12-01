# DPO PUTARAN 2 (23 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "DPO PUTARAN 2".
# Awal & acuan = sft_k5_d464. Data = DPO1 + DPO2 (gabungan murni A+C), resep IDENTIK DPO1 -> checkpoints/dpo2_k5_d464.bin.
# Sesudahnya: python uji_v45.py (set uji BARU topik t5) -- DPO2 lawan DPO1, panel v2.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_dpo_gpu.exe" `
    checkpoints/sft_k5_d464.bin `
    checkpoints/dpo2_k5_d464.bin `
    data/dpo2/dpo_latih_menang.bin data/dpo2/dpo_latih_kalah.bin `
    data/dpo2/dpo_latih_menang_ref.txt data/dpo2/dpo_latih_kalah_ref.txt `
    data/dpo2/dpo_val_menang.bin data/dpo2/dpo_val_kalah.bin `
    data/dpo2/dpo_val_menang_ref.txt data/dpo2/dpo_val_kalah_ref.txt `
    data/dpo/sftval_2000.bin `
    2 `
    0.00005 `
    16 `
    0.1 `
    0.05 `
    0 `
    1337 >> log_dpo2_k5_d464.txt 2>&1
