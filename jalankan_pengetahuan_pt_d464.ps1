# V31 (12 Nov 2026): PENGETAHUAN DI PRETRAINING. Resep IDENTIK jalankan_audit_k4_d464.ps1 (d464, 2 lapis, 4 epoch,
# lr 1,2e-3, init_fanin, offset_acak, val bersih, batch 16, seed 1337) KECUALI korpus: data/pretrain_dialog_colab4_pengetahuan.txt
# = k4 + 1.513 fakta tulisan Claude (6.074 pasangan, 40.398 blok, ~27 lihat/fakta/epoch, 2,83% kata, disisipkan acak;
# data_prep/buat_pretrain_pengetahuan.py; pertanyaan yang tak dijawab jawabannya dibuang lewat data_prep/rapikan_fakta_claude*.py).
# SFT = sft_k4_train IDENTIK (tanpa fakta). Pembanding: sft_audit_k4_d464 (sudah ada).
# Rancangan & ukuran ditetapkan sebelum training: komentar V31 di uji_bicara.py.
# Ongkos di GPU normal (75-85 W): pretraining ~7 jam + SFT ~5 jam; di 30 W ~2,4x lebih lama.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (pretraining tiap 20.000 chunk, SFT tiap 5.000 langkah).
# Sesudah SFT (pengukuran, tidak melatih): held-out, recall dev, calon + MMI + lembar buta v31.

Set-Location "D:\Project Pribadi\AliceBrain"
$selesai = (Test-Path log_pengetahuan_pt_d464.txt) -and (Select-String -Path log_pengetahuan_pt_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_audit.exe" `
        1337 `
        checkpoints/pengetahuan_pt_d464.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        464 `
        1856 `
        data/pretrain_dialog_colab4_pengetahuan.txt `
        data/pretrain_val_colab_heldout.txt `
        2 `
        1 `
        0.02 `
        0.0012 `
        data/vocab_cerita.bpe `
        2 `
        offset_acak `
        16 `
        init_fanin >> log_pengetahuan_pt_d464.txt 2>&1
    $selesai = Select-String -Path log_pengetahuan_pt_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $selesai) { exit 1 }

$sft = (Test-Path log_sft_pengetahuan_pt_d464.txt) -and (Select-String -Path log_sft_pengetahuan_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $sft) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/pengetahuan_pt_d464.bin `
        checkpoints/sft_pengetahuan_pt_d464.bin `
        data/sft_k4_train.bin `
        data/audit_heldout/baru.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_pengetahuan_pt_d464.txt 2>&1
    $sft = Select-String -Path log_sft_pengetahuan_pt_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $sft) { exit 1 }

python ukur_heldout.py checkpoints/sft_audit_k4_d464.bin checkpoints/sft_pengetahuan_pt_d464.bin *> log_v31_heldout.txt
python uji_fakta_claude.py recall_pt *> log_v31_recall.txt
python uji_bicara.py siapkan31 *> log_v31_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
$b = "checkpoints/sft_audit_k4_d464.bin"; $p = "checkpoints/sft_pengetahuan_pt_d464.bin"
foreach ($k in @(@("b10","10",$b), @("p10","10",$p), @("b11","11",$b), @("p11","11",$p), @("bc","c",$b), @("pc","c",$p))) {
    python pilih_mmi.py siapkan ($k[0] + "_31") data/uji_bicara/calon_v31.json $k[0] $k[1] $k[2] *>> log_v31_siapkan.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
python uji_bicara.py lembar31
