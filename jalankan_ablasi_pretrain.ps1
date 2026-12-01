# LENGAN ABLASI: pretraining di korpus yang relasi kueri->jawabannya DIRUSAK.
#
# Argumen train_gpu.exe semuanya POSISIONAL, dan disalin dari header
# log_uji_pretrain.txt supaya lengan ini berbeda dari lengan asli HANYA pada korpus:
#
#   seed 1337 | adam_cosine | wd 0.01 | 1 epoch/ronde | puncak 1.0 | seq_len 32
#   fraksi 1.0 | tambahan 0 MB | d_model 116 | d_ff 464
#   korpus ACAK (train + val) | ronde maks 2 | 1 siklus | ambang 0.02
#   lr 0.0006 | vocab_cerita.bpe (8000 token) | kedalaman awal 2
#
# CATATAN SEED -- baca sebelum menafsirkan hasilnya:
# Seed run pretraining ASLI tidak pernah dicetak ke log dan tidak bisa dipulihkan.
# Jadi lengan ini memakai seed tetap 1337, sementara lengan asli memakai seed yang
# tidak diketahui. Artinya selisih yang terukur nanti mengandung sedikit derau seed
# di atas efek korpus. Itu bisa ditanggung KALAU hasilnya tegas (mendekati 60,9%
# atau mendekati 58,1%). Kalau mendarat di tengah, lengan asli harus diulang dengan
# seed 1337 juga sebelum kesimpulan apa pun diambil.
#
# Biaya: ~33 menit (1 epoch, ~1994 detik di log run pertama).
# Sesudah ini selesai, tugas semantik dijalankan dari bobotnya:
#   .\latih_semantik_gpu.exe --train data/gabungan_train.bin --val data/xpersona_val.bin `
#     --maks-blok 0 --epoch 6 --init-fanin --init-dari checkpoints/uji_pretrain_acak.bin
# (hapus dulu checkpoints/model_semantik_gpu*.bin, kalau tidak ia akan MELANJUTKAN
#  run lama alih-alih mulai dari bobot ablasi -- checkpoint semantik selalu menang)

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu.exe" `
    1337 `
    checkpoints/uji_pretrain_acak.bin `
    adam_cosine `
    0.01 `
    1 `
    1.0 `
    32 `
    1.0 `
    0.0 `
    116 `
    464 `
    data/pretrain_dialog_acak.txt `
    data/pretrain_dialog_val_acak.txt `
    2 `
    1 `
    0.02 `
    0.0006 `
    data/vocab_cerita.bpe `
    2 `
    *> log_uji_pretrain_acak.txt
