# DPO PERTAMA (23 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "DPO: DATA & UJI".
# Awal & acuan = sft_k5_d464 (v43 SERI). Data = gabungan murni A+C: 2.009 pasangan latih / 222 val (val menurut pesan).
# Resep asap: lr 5e-5, batch 16 pasangan, beta 0,1, alpha 0,05 (nll menang, penahan kefasihan), wd 0, seed 1337, 2 epoch.
# Keluaran: checkpoints/dpo_k5_d464.bin (epoch dgn akurasi preferensi val tertinggi) + _ep1/_ep2. Run pendek (menit).
# Sesudahnya: python uji_v44.py (set uji BARU) -- DPO lawan sft_k5_d464, panel v2.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_dpo_gpu.exe" `
    checkpoints/sft_k5_d464.bin `
    checkpoints/dpo_k5_d464.bin `
    data/dpo/dpo_latih_menang.bin data/dpo/dpo_latih_kalah.bin `
    data/dpo/dpo_latih_menang_ref.txt data/dpo/dpo_latih_kalah_ref.txt `
    data/dpo/dpo_val_menang.bin data/dpo/dpo_val_kalah.bin `
    data/dpo/dpo_val_menang_ref.txt data/dpo/dpo_val_kalah_ref.txt `
    data/dpo/sftval_2000.bin `
    2 `
    0.00005 `
    16 `
    0.1 `
    0.05 `
    0 `
    1337 >> log_dpo_k5_d464.txt 2>&1
