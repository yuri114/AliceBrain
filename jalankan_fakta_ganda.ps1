# Uji belajar fakta lewat banyak parafrase (6 Nov 2026, lanjutan uji_simpan_fakta.py). SFT lanjutan dari sft_k4_d464 pada
# data/sft_fakta_ganda (200 pasangan fakta + 1.800 sampel k4), 5 epoch, lr 1e-4, batch 16, wd 0,01, seed 1337.
# Ongkos: ~600 langkah, beberapa menit. Lalu ukur otomatis (uji_fakta_ganda.py ukur), hasil ke log_fakta_ganda_ukur.txt.
# DITETAPKAN SEBELUM TRAINING -- UTAMA: pilihan 1 dari 8 di parafrase uji L, ep5 lawan lama. Lihat docstring uji_fakta_ganda.py.

Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/sft_k4_d464.bin `
    checkpoints/sft_fakta_d464.bin `
    data/sft_fakta_ganda.bin `
    data/audit_heldout/baru.bin `
    5 `
    0.0001 `
    16 `
    0.01 `
    1337 >> log_sft_fakta_d464.txt 2>&1
if (-not (Select-String -Path log_sft_fakta_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)) { exit 1 }
python uji_fakta_ganda.py ukur *> log_fakta_ganda_ukur.txt
