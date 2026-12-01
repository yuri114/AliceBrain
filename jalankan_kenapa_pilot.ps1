# Pilot data "kenapa" (6 Nov 2026, lanjutan v28): SFT lanjutan dari sft_k4_d464 pada data/sft_kenapa_campur (pasangan
# tanya_pengetahuan yang SUDAH ADA dari batch 30 Sep, topik uji dibuang, + sampel k4 sama banyak; data_prep/buat_sft_kenapa.py).
# Resep: 2 epoch, lr 1e-4 (SFT utama 3e-4 -- ini lanjutan), batch 16, wd 0,01, seed 1337. Val = held-out bersih baru.bin.
# Ongkos: ~1.100 langkah, beberapa menit. Sesudah selesai: calon, MMI, dan lembar buta v29 dibuat otomatis.
# DITETAPKAN SEBELUM TRAINING -- UTAMA: nyambung M_p9 lawan M_b9 (uji_bicara.py hasil29). Lihat komentar V29.

Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/sft_k4_d464.bin `
    checkpoints/sft_kenapa_d464.bin `
    data/sft_kenapa_campur.bin `
    data/audit_heldout/baru.bin `
    2 `
    0.0001 `
    16 `
    0.01 `
    1337 >> log_sft_kenapa_d464.txt 2>&1
if (-not (Select-String -Path log_sft_kenapa_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)) { exit 1 }

python uji_bicara.py siapkan29 *> log_v29_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($k in @(@("b9","9","checkpoints/sft_k4_d464.bin"), @("p9","9","checkpoints/sft_kenapa_d464.bin"),
                 @("bc","c","checkpoints/sft_k4_d464.bin"), @("pc","c","checkpoints/sft_kenapa_d464.bin"))) {
    python pilih_mmi.py siapkan $k[0] data/uji_bicara/calon_v29.json $k[0] $k[1] $k[2] *>> log_v29_siapkan.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
python uji_bicara.py lembar29
