# TUNING LR UNTUK BATCHING PARALEL (29 Sep 2026, audit temuan #3).
#
# Batching paralel sudah TERBUKTI setara secara gradien (engine_gpu/test_batch_setara.cu) dan
# batch=1 lolos regresi. Yang BELUM diketahui: lr berapa yang dibutuhkan batch>1. Batch 16 =
# langkah optimizer 1/16, jadi lr 0.0006 (resep batch=1) hampir pasti terlalu kecil -- di uji
# regresi 1 MB, batch 16 dengan lr sama berakhir val 5,66 lawan 4,49.
#
# Rancangan: potongan 7 MB korpus Colab (~10%), 1 epoch cosine utuh, resep & arsitektur identik
# generator terbaik (d116, 2 lapis, wd 0.01, vocab_cerita, seed 1337). Validasi = val Colab penuh.
#   R0: batch 1,  lr 0.0006   <- patokan (resep sekarang)
#   R1: batch 16, lr 0.0012
#   R2: batch 16, lr 0.0024   <- penskalaan akar (sqrt 16 = 4x)
#   R3: batch 16, lr 0.0048
# Aturan (ditulis SEBELUM melihat hasil): pilih lr batch 16 dengan val terendah. Kalau val-nya
# <= R0 + 1% -> batching layak dipakai (dengan lr itu) untuk model yang lebih besar. Kalau semua
# > R0 + 1%, catat jurangnya; batching tetap bisa dipakai tapi dengan harga kualitas yang tercatat.
# CATATAN: 1 epoch kecil (~2.3k langkah batch 16) cenderung memihak lr tinggi; hasilnya patokan
# awal, bukan vonis untuk run 4 epoch penuh.
#
# Ongkos perkiraan: tokenisasi potongan ~1 menit, R0 ~8 menit, R1-R3 ~4 menit per run -> ~25 menit.

Set-Location "D:\Project Pribadi\AliceBrain"

$runs = @(
    @{ nama = "R0"; batch = "1";  lr = "0.0006" },
    @{ nama = "R1"; batch = "16"; lr = "0.0012" },
    @{ nama = "R2"; batch = "16"; lr = "0.0024" },
    @{ nama = "R3"; batch = "16"; lr = "0.0048" }
)
foreach ($r in $runs) {
    $ckpt = "checkpoints/tuning_batch_$($r.nama).bin"
    if (Test-Path $ckpt) { Write-Host "BERHENTI: $ckpt sudah ada (akan di-resume)."; exit 1 }
}

foreach ($r in $runs) {
    $log = "log_tuning_batch_$($r.nama).txt"
    $t = Measure-Command {
        & ".\train_gpu_batch.exe" `
            1337 `
            "checkpoints/tuning_batch_$($r.nama).bin" `
            adam_cosine `
            0.01 `
            1 `
            1.0 `
            64 `
            1.0 `
            0 `
            116 `
            464 `
            data/tuning_batch_train.txt `
            data/pretrain_dialog_val.txt `
            2 `
            1 `
            0.02 `
            $r.lr `
            data/vocab_cerita.bpe `
            2 `
            - `
            $r.batch > $log 2>&1
    }
    $baris = Select-String -Path $log -Pattern "epoch  1 ->" | Select-Object -First 1
    Write-Host ("{0}  batch={1,-3} lr={2,-7} {3,6:N1} menit  | {4}" -f $r.nama, $r.batch, $r.lr, $t.TotalMinutes, $baris.Line)
}
