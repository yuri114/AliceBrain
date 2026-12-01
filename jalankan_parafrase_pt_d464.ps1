# V33 (15 Nov 2026): KERAGAMAN PARAFRASE, DOSIS TETAP. SFT dari checkpoints/pengetahuan_pt_d464.bin (pretraining k4 + fakta, v31)
# pada data/sft_k4_parafrase_train.bin = sft_k4_train UTUH + pasangan fakta 2,06% (60.520 baris, tepat 40 lihat/fakta) dengan
# pertanyaan lama v32 + 13.262 parafrase baru tulisan Claude (data/fakta_claude/parafrase/, penjaga bocor Jaccard >= 0,5 lawan
# v10/v11/dev; data_prep/buat_sft_parafrase.py lalu buat_sft.exe). Satu-satunya beda dari v32 = keragaman pertanyaan per fakta.
# Resep SFT IDENTIK v31/v32: 1 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337, val = held-out `baru`.
# Rancangan & ukuran ditetapkan sebelum training: komentar V33 di uji_bicara.py.
# Ongkos: ~184.000 langkah ~5,3 jam di GPU normal (85 W); di 30 W ~2,4x lebih lama.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).
# Sesudah SFT (pengukuran, tidak melatih): held-out, recall dev, laten, diagnosis ambil-fakta, calon q + MMI + lembar buta v33.

Set-Location "D:\Project Pribadi\AliceBrain"
$sft = (Test-Path log_sft_parafrase_pt_d464.txt) -and (Select-String -Path log_sft_parafrase_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $sft) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/pengetahuan_pt_d464.bin `
        checkpoints/sft_parafrase_pt_d464.bin `
        data/sft_k4_parafrase_train.bin `
        data/audit_heldout/baru.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_parafrase_pt_d464.txt 2>&1
    $sft = Select-String -Path log_sft_parafrase_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $sft) { exit 1 }

$b = "checkpoints/sft_audit_k4_d464.bin"; $r = "checkpoints/sft_rehearsal_pt_d464.bin"; $q = "checkpoints/sft_parafrase_pt_d464.bin"
python ukur_heldout.py $b $r $q *> log_v33_heldout.txt
python uji_fakta_claude.py recall_pt $q *> log_v33_recall.txt
python ukur_laten_fakta.py $r $q *> log_v33_laten.txt
python diag_ambil_fakta.py $r $q *> log_v33_diag.txt
python uji_bicara.py siapkan33 *> log_v33_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($k in @(@("q10","10"), @("q11","11"), @("qc","c"))) {
    python pilih_mmi.py siapkan ($k[0] + "_33") data/uji_bicara/calon_v33.json $k[0] $k[1] $q *>> log_v33_siapkan.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
python uji_bicara.py lembar33
