# V32 (14 Nov 2026): REHEARSAL. SFT dari checkpoints/pengetahuan_pt_d464.bin (pretraining k4 + fakta, v31) pada
# data/sft_k4_rehearsal_train.bin = sft_k4_train UTUH + pasangan fakta latih 2,04% (58.838 contoh, ~40 lihat/fakta; dev tak
# dilatih; 29 fakta berjawaban panjang terlewat >65 token; data_prep/buat_sft_rehearsal.py lalu buat_sft.exe).
# Resep SFT IDENTIK v31/audit: 1 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337, val = held-out `baru`.
# Rancangan & ukuran ditetapkan sebelum training: komentar V32 di uji_bicara.py.
# Ongkos: ~180.600 langkah ~5,2 jam di GPU normal (85 W); di 30 W ~2,4x lebih lama.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).
# Sesudah SFT (pengukuran, tidak melatih): held-out, recall dev, laten, calon r + MMI + lembar buta v32.

Set-Location "D:\Project Pribadi\AliceBrain"
$sft = (Test-Path log_sft_rehearsal_pt_d464.txt) -and (Select-String -Path log_sft_rehearsal_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $sft) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/pengetahuan_pt_d464.bin `
        checkpoints/sft_rehearsal_pt_d464.bin `
        data/sft_k4_rehearsal_train.bin `
        data/audit_heldout/baru.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_rehearsal_pt_d464.txt 2>&1
    $sft = Select-String -Path log_sft_rehearsal_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $sft) { exit 1 }

$b = "checkpoints/sft_audit_k4_d464.bin"; $p = "checkpoints/sft_pengetahuan_pt_d464.bin"; $r = "checkpoints/sft_rehearsal_pt_d464.bin"
python ukur_heldout.py $b $p $r *> log_v32_heldout.txt
python uji_fakta_claude.py recall_pt $r *> log_v32_recall.txt
python ukur_laten_fakta.py $b $p $r *> log_v32_laten.txt
python uji_bicara.py siapkan32 *> log_v32_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($k in @(@("r10","10"), @("r11","11"), @("rc","c"))) {
    python pilih_mmi.py siapkan ($k[0] + "_32") data/uji_bicara/calon_v32.json $k[0] $k[1] $r *>> log_v32_siapkan.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
python uji_bicara.py lembar32
