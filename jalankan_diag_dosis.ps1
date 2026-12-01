# UJI DIAGNOSTIK DOSIS (16 Nov 2026, sesudah audit besar). Bukan percobaan produksi; checkpoint-nya tidak dipakai uji bicara.
# Pertanyaan: kalau hafalan fakta didorong sampai hampir penuh, apakah ketepatan memilih fakta di kalimat BARU ikut naik?
# SFT lanjutan dari checkpoints/sft_rehearsal_pt_d464.bin (v32) pada data/sft_diag_dosis_train.bin (pasangan fakta latih v32 x8 +
# sampel k4 1/3; data_prep/buat_sft_diag_dosis.py lalu buat_sft.exe), 8 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337,
# val = held-out `baru` (ongkos). Checkpoint tiap epoch: checkpoints/diag_dosis_d464_ep<N>.bin.
# Ongkos: 8 x 3.922 langkah = 31.376 langkah, ~1 jam di GPU normal (85 W); di 30 W ~2,4x lebih lama. Lalu pengukuran
# ep2/ep4/ep8 ~1,4 jam (ep0 sudah di-cache); diag_dosis.py, rancangan & tafsir ditetapkan di docstring-nya.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah & akhir epoch).

Set-Location "D:\Project Pribadi\AliceBrain"
$sft = (Test-Path log_sft_diag_dosis_d464.txt) -and (Select-String -Path log_sft_diag_dosis_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $sft) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/sft_rehearsal_pt_d464.bin `
        checkpoints/diag_dosis_d464.bin `
        data/sft_diag_dosis_train.bin `
        data/audit_heldout/baru.bin `
        8 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_diag_dosis_d464.txt 2>&1
    $sft = Select-String -Path log_sft_diag_dosis_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $sft) { exit 1 }

# Diukur ep0 (v32), ep2, ep4, ep8: ~27 menit per checkpoint (680 rb pasangan); UTAMA = ep8 lawan ep0.
$cks = @("checkpoints/sft_rehearsal_pt_d464.bin", "checkpoints/diag_dosis_d464_ep2.bin", "checkpoints/diag_dosis_d464_ep4.bin", "checkpoints/diag_dosis_d464_ep8.bin")
python diag_dosis.py @cks *> log_diag_dosis.txt
