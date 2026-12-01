# TUNING LR UNTUK d=232 (29 Sep 2026) -- sebelum run skala penuh.
#
# lr 4,8e-3 dipilih untuk d=116 batch 16 (jalankan_tuning_batch.ps1). Model lebih LEBAR biasanya
# butuh lr lebih kecil, jadi lr itu tidak boleh dipakai begitu saja di d=232.
# Rancangan sama dengan tuning batch: potongan 7 MB korpus Colab, 1 epoch cosine utuh, batch 16,
# train_gpu_cepat.exe, seed 1337, val Colab penuh. d_model 232, d_ff 928, 2 lapis.
#   L1: lr 0,0012   L2: lr 0,0024   L3: lr 0,0048
# Aturan (ditulis SEBELUM hasil): pilih lr dengan val terendah. Kalau yang terendah di UJUNG rentang
# (0,0012 atau 0,0048), catat -- optimum mungkin di luar rentang.
# Pembanding d=116 di potongan sama (R3, lr 0,0048): val 3,3847-3,3935 (rerata 3,3887, 6 run).
#
# Ongkos perkiraan (charger 220 W, P0): d232 2,76 ms/chunk -> ~2 menit per run -> ~6-8 menit.

Set-Location "D:\Project Pribadi\AliceBrain"

$runs = @(
    @{ nama = "L1"; lr = "0.0012" },
    @{ nama = "L2"; lr = "0.0024" },
    @{ nama = "L3"; lr = "0.0048" }
)
foreach ($r in $runs) {
    $ckpt = "checkpoints/skala_lr232_$($r.nama).bin"
    if (Test-Path $ckpt) { Write-Host "BERHENTI: $ckpt sudah ada (akan di-resume)."; exit 1 }
}
foreach ($r in $runs) {
    $log = "log_skala_lr232_$($r.nama).txt"
    $t = Measure-Command {
        & ".\train_gpu_cepat.exe" `
            1337 "checkpoints/skala_lr232_$($r.nama).bin" adam_cosine 0.01 1 1.0 64 1.0 0 `
            232 928 data/tuning_batch_train.txt data/pretrain_dialog_val.txt 2 1 0.02 $r.lr `
            data/vocab_cerita.bpe 2 - 16 > $log 2>&1
    }
    $baris = Select-String -Path $log -Pattern "epoch  1 ->" | Select-Object -First 1
    $param = Select-String -Path $log -Pattern "parameter ===" | Select-Object -First 1
    Write-Host ("{0}  lr={1,-7} {2,6:N1} menit  | {3} | {4}" -f $r.nama, $r.lr, $t.TotalMinutes, $param.Line, $baris.Line)
}
