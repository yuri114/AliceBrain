# Uji DOSIS belajar fakta (9 Nov 2026, lanjutan jalankan_fakta_ganda.ps1). Fakta & set uji SAMA; data/sft_fakta_dosis = 200 pasangan
# fakta x4 + 8.000 sampel k4 (uji_fakta_ganda.py siapkan 4 8000 ...). SFT lanjutan dari sft_k4_d464: 5 epoch, lr 3e-4, batch 16,
# wd 0,01, seed 1337 -> ~100 kali lihat per fakta. Ongkos: ~2.750 langkah, ~5 menit. Lalu ukur otomatis -> log_fakta_dosis_ukur.txt.
# DITETAPKAN SEBELUM TRAINING -- UTAMA: % calon memuat kata kunci BENAR di parafrase uji L, ep5 lawan lama (docstring uji_fakta_ganda.py).

Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/sft_k4_d464.bin `
    checkpoints/sft_dosis_d464.bin `
    data/sft_fakta_dosis.bin `
    data/audit_heldout/baru.bin `
    5 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_dosis_d464.txt 2>&1
if (-not (Select-String -Path log_sft_dosis_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)) { exit 1 }
python uji_fakta_ganda.py ukur sft_dosis_d464 *> log_fakta_dosis_ukur.txt
