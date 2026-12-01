# PRETRAINING KOHEREN: dialog sedomain + cerita utuh (data/pretrain_cerita.txt, 66,7 MB).
#
# Resep IDENTIK dengan batang terbaik sekarang (uji_pretrain_t64_e4.bin, ppl 17,4):
#   seed 1337 | adam_cosine | wd 0.01 | 4 epoch/ronde | seq_len 64 | d_model 116 | d_ff 464
#   lr 0.0006 | vocab_cerita.bpe | kedalaman awal 2 | 1 siklus
# Yang berubah HANYA korpusnya: 18,7 MB dialog -> 66,7 MB (28% dialog, 72% cerita utuh).
#
# Pertanyaan: apakah bahasa yang KOHEREN menggerakkan makna? Kalau ya, generasi dialog
# tambahan (~30-80 batch) layak dibayar sesudahnya. Kalau nol, tidak.
#
# Validasi tetap data/pretrain_dialog_val.txt -> ppl sebanding langsung dengan 17,4.
# ppl BUKAN hasilnya (17,4 lawan 23,9 berakhir seri di tugas 3-kandidat). Hasilnya baru ada
# sesudah tugas semantik + tiga penggaris di ujian.
#
# Ongkos perkiraan: tokenisasi ~7 menit (sekali), lalu ~1-1,4 jam per epoch -> ~4-5,5 jam.

Set-Location "D:\Project Pribadi\AliceBrain"

if (Test-Path "data/pretrain_cerita.txt.tok") {
    Write-Host "BERHENTI: ada cache data/pretrain_cerita.txt.tok -- periksa vocab-nya dulu."
    exit 1
}

& ".\train_gpu.exe" `
    1337 `
    checkpoints/uji_pretrain_cerita.bin `
    adam_cosine `
    0.01 `
    4 `
    1.0 `
    64 `
    1.0 `
    0.0 `
    116 `
    464 `
    data/pretrain_cerita.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    0.0006 `
    data/vocab_cerita.bpe `
    2 `
    *> log_uji_pretrain_cerita.txt
