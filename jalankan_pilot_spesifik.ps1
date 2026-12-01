# V36 PILOT "BALASAN SPESIFIK" (desain 18 Nov 2026, lihat docstring pilot_spesifik.py -- tafsir ditetapkan sebelum data ditulis).
# PRASYARAT: data pilot sudah ditulis (data/sft_spesifik/tulis_NN.tsv) dan `python pilot_spesifik.py bangun` sudah jalan.
# Dua SFT lanjutan dari v32 (sft_rehearsal_pt_d464), resep pilot v29: 2 epoch, lr 1e-4, batch 16, wd 0,01, seed 1337.
#   P = data/sft_spesifik_campur (pilot x4 + k4 sama banyak)   K = data/sft_spesifik_kontrol (k4, jumlah contoh sama)
# Ongkos: dua run kecil (~600 pasangan x4 x2 + k4 -> beberapa ribu langkah), perkiraan < 1 jam total di GPU normal.
# Sesudah training (pengukuran, tidak melatih): held-out berpasangan P lawan K, calon + MMI v13, lembar berpasangan & kelompok.

Set-Location "D:\Project Pribadi\AliceBrain"
foreach ($n in @("campur", "kontrol")) {
    if (-not (Test-Path "data/sft_spesifik_$n.bin")) {
        & ".\buat_sft.exe" "data/sft_spesifik_$n.tsv" data/vocab_cerita.bpe "data/sft_spesifik_$n.bin" "data/sft_spesifik_${n}_lewat.txt"
        if ($LASTEXITCODE -ne 0) { exit 1 }
    }
}
foreach ($x in @(@("campur", "sft_spesifik_d464"), @("kontrol", "sft_spesifik_kontrol_d464"))) {
    $log = "log_" + $x[1] + ".txt"
    $selesai = (Test-Path $log) -and (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
    if (-not $selesai) {
        & ".\latih_sft_gpu.exe" `
            checkpoints/sft_rehearsal_pt_d464.bin `
            ("checkpoints/" + $x[1] + ".bin") `
            ("data/sft_spesifik_" + $x[0] + ".bin") `
            data/audit_heldout/baru.bin `
            2 `
            0.0001 `
            16 `
            0.01 `
            1337 >> $log 2>&1
        if (-not (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)) { exit 1 }
    }
}
python ukur_heldout.py checkpoints/sft_spesifik_d464.bin checkpoints/sft_spesifik_kontrol_d464.bin *> log_v36_heldout.txt
python pilot_spesifik.py siapkan *> log_v36_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
python pilot_spesifik.py lembar
