# PLAFON TOKENIZER BATAS KATA (16 Nov 2026, lanjutan probe parafrase). Melatih DUA tokenizer pembanding (bukan model):
# kontrol (aturan lama) dan kata (pisah_kata: spasi hanya di akhir token), sama-sama 8.000 token dari 10 MB pertama
# data/train_cerita.txt, lalu mengukur plafon kecocokan parafrase (ukur_vocab_parafrase.py; tafsir di docstring-nya).
# Ongkos: ~5 menit per tokenizer (CPU) + < 1 menit pengukuran. Vocab produksi data/vocab_cerita.bpe TIDAK disentuh.
# JEDA: tutup saja; jalankan ulang -> tokenizer yang sudah jadi dilewati.

Set-Location "D:\Project Pribadi\AliceBrain"
if (-not (Test-Path data/vocab_kontrol.bpe)) {
    & ".\latih_vocab_kata.exe" data/train_cerita.txt 8000 data/vocab_kontrol.bpe 10000000 *> log_vocab_kontrol.txt
}
if (-not (Test-Path data/vocab_kata.bpe)) {
    & ".\latih_vocab_kata.exe" data/train_cerita.txt 8000 data/vocab_kata.bpe 10000000 pisah_kata *> log_vocab_kata.txt
}
python ukur_vocab_parafrase.py data/vocab_cerita.bpe data/vocab_kontrol.bpe data/vocab_kata.bpe *> log_vocab_parafrase.txt
