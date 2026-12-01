# TUNING LR UNTUK d=464 (30 Sep 2026) -- sebelum pretraining d464.
#
# Konteks: uji bicara v11 -- di bawah SFT, kapasitas menolong (sft_d232 43% lawan sft_d116 23% nyambung, p = 0,0008).
# Langkah berikut: d464 (8,93 jt param, 2,8x d232) dengan korpus yang ada (opsi 1, pilihan user).
# lr terbaik d232 = 2,4e-3 (setengah d116); model lebih lebar -> dugaan lr lebih kecil lagi.
# Rancangan sama dengan tuning d232: potongan 7 MB korpus Colab, 1 epoch cosine utuh, batch 16, seed 1337,
# train_gpu_cepat.exe, val Colab penuh. d_model 464, d_ff 1856, 2 lapis.
#   M1: lr 0,0006   M2: lr 0,0012   M3: lr 0,0024
# Aturan (ditulis SEBELUM hasil): pilih lr dengan val terendah. Kalau terendah di UJUNG rentang, catat
# (optimum mungkin di luar rentang). Catatan: 1 epoch pendek cenderung memihak lr tinggi.
# Pembanding di potongan sama: d232 lr 2,4e-3 val 3,3112; d116 lr 4,8e-3 rerata 3,3887.
#
# Ongkos perkiraan (charger 220 W, P0): 6,8 ms/chunk -> ~4 menit per run -> ~12-15 menit.

Set-Location "D:\Project Pribadi\AliceBrain"

$runs = @(
    @{ nama = "M1"; lr = "0.0006" },
    @{ nama = "M2"; lr = "0.0012" },
    @{ nama = "M3"; lr = "0.0024" }
)
foreach ($r in $runs) {
    $ckpt = "checkpoints/skala_lr464_$($r.nama).bin"
    if (Test-Path $ckpt) { Write-Host "BERHENTI: $ckpt sudah ada (akan di-resume)."; exit 1 }
}
foreach ($r in $runs) {
    $log = "log_skala_lr464_$($r.nama).txt"
    $t = Measure-Command {
        & ".\train_gpu_cepat.exe" `
            1337 "checkpoints/skala_lr464_$($r.nama).bin" adam_cosine 0.01 1 1.0 64 1.0 0 `
            464 1856 data/tuning_batch_train.txt data/pretrain_dialog_val.txt 2 1 0.02 $r.lr `
            data/vocab_cerita.bpe 2 - 16 > $log 2>&1
    }
    $baris = Select-String -Path $log -Pattern "epoch  1 ->" | Select-Object -First 1
    $param = Select-String -Path $log -Pattern "parameter ===" | Select-Object -First 1
    Write-Host ("{0}  lr={1,-7} {2,6:N1} menit  | {3} | {4}" -f $r.nama, $r.lr, $t.TotalMinutes, $param.Line, $baris.Line)
}
