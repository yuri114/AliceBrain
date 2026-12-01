# AliceBrain — Neural Network C++ Sendiri buat Project Alice (Fase 1: Fondasi Bahasa)

Rencana lengkap: `C:\Users\yurim\.claude\plans\dokumen-ini-aku-buat-quiet-wren.md`

Tujuan: bikin neural network sendiri (C++, dari nol, bukan pakai framework) yang suatu
saat bisa dipakai Project Alice, lewat 2 fase realistis -- **fase 1 (di sini): fondasi
bahasa** (dilatih di korpus Indonesia asli, tujuannya cuma fasih berbahasa), lalu fase 2
(nanti, terpisah): distillation dari Alice (Gemma2 fine-tuned) buat nyempitin ke perilaku
spesifik Alice.

Reuse dari `NeuralNetLearning/` (kurikulum belajar 12 pelajaran, terverifikasi jalan
nyata): engine autodiff + arsitektur Transformer (multi-head attention + Pre-LN
LayerNorm) dari Pelajaran 10 -- diadaptasi, bukan ditulis ulang.

---

## ⚠ STATUS PROYEK (8 September 2026): DIPARKIR — jadi jalur riset "Alice v2"

**AliceBrain TIDAK dipakai di produksi Project Alice, dan tidak sedang dikerjakan.**
Keputusan user 8 Sep 2026: lanjut sebagai riset terpisah dengan nama **model v2 Alice**,
disetel ulang belakangan. Baca bagian ini dulu sebelum melanjutkan apa pun di bawah.

### Kenapa diparkir — bukan karena gagal, tapi karena ekonominya

Peran yang direncanakan adalah "lapisan pertama": meruteka + bicara dengan kepribadian,
menggantikan `alice-v2026.08.gguf` (1.834 MB residen). Alasannya RAM & latensi, dan alasan
itu **benar**. Yang meleset adalah asumsi soal siapa lawannya.

Ternyata yang meruteka di produksi bukan Gemma2 — sudah lama bukan. `app/router.py`
melakukannya dengan embedding, dan biayanya **praktis nol**: `query_emb` toh sudah dihitung
untuk retrieval memori, jadi routing cuma menumpang satu perkalian matriks kecil di atasnya.
AliceBrain masuk perlombaan yang lawannya sudah menang dengan biaya nol.

Lebih jauh: semua yang terbukti bisa dikerjakan AliceBrain juga bisa dikerjakan embedder yang
**sudah termuat**; sedangkan yang tidak bisa dikerjakan embedder (mengarang kalimat) juga
tidak bisa dikerjakan AliceBrain. Embedder tidak bisa dilepas karena bank kalimat dan memori
butuh pencarian — dan pencarian itu operasi dua-teks, persis yang AliceBrain gagal total.

### Batas kemampuan yang terukur (ini temuan paling berharga dari seluruh proyek)

Pemisahannya tegas, bukan gradasi kesulitan. Setup identik (basis sama, lr sama, format sama):

| Bentuk tugas | Hasil |
|---|---|
| SATU teks → label (rute, emosi, format) | **99%** |
| Memilih dari daftar TETAP yang sudah dihafal | sempurna |
| Membandingkan/menghubungkan DUA teks | **acak, di SEMUA konfigurasi** |
| Mengarang kalimat baru | rusak (kata-salad) |

Enam dugaan disingkirkan satu per satu untuk baris ketiga: data tugas 500x, ukuran 2,5x
(d512), panjang konteks, pengenceran gradien 12x, kekuatan sinyal (patokan 100%), dan
kedalaman (komposisi 2 lapis). Di tugas yang bisa dipecahkan **sempurna** dengan menghitung
kata bersama, model tetap menjawab "ya" 150/150. Dan patokan hitung-kata 5 baris kode (46%)
**mengalahkan** d512 (39%) di tugas pencocokan.

Rincian lengkap ada di memori sesi: `alicebrain_skala_data.md`.

### Rancangan produksi Alice yang berlaku sekarang

| Pekerjaan | Pelaksana |
|---|---|
| meruteka math/code/kontrol/ngobrol | embedding + cosine (`app/router.py`) |
| bicara — yang sering ditanya | bank kalimat (`app/bank_ngobrol.py`) |
| bicara — yang baru | Gemma2 `alice-v2026.08.gguf` |
| tag emosi | ikut kalimat bank / dihasilkan Gemma2 |

Tujuan awal (melepas 1.834 MB residen) tetap dikejar, lewat jalan lain: menumbuhkan cakupan
bank sampai Gemma2 bisa pindah dari residen ke dimuat-saat-perlu. Ukurannya **hit rate bank
per sesi**, bukan perasaan.

### Catatan untuk yang melanjutkan nanti

- Kalimat "fase 2: distillation dari Alice" di pengantar atas **sudah tersalip pengukuran**.
  Distillation tidak akan menolong: yang kurang bukan target latihan, melainkan kemampuan
  menghubungkan dua teks dan mengarang — dan enam dugaan di atas menutup jalur membesarkan
  rancangan ini.
- Kapasitas masih membayar (d256→d512 = −4,5%, ~15x lebih efektif daripada data), TAPI
  eksponen penskalaannya tipis (~0,049 lawan 0,07–0,10 umumnya) dan perplexity sudah **tiga
  kali** terbukti bergerak berlawanan dengan kemampuan tugas. Membesarkan model membeli
  perplexity, bukan kemampuan yang dibutuhkan.
- VRAM sama sekali bukan penghambat (d512: 223 MB latih / 27,9 MB inference dari 6 GB).
  Yang membatasi **waktu training** — d512 kedalaman 1 makan 30,3 jam untuk satu epoch.
- Satu celah yang belum diukur kalau mau memberi AliceBrain peran nyata: gerbang "apakah
  ucapan ini ditujukan ke Alice?" sebelum apa pun di-encode (tugas satu-teks → label, cocok
  dengan kemampuannya yang 99%). Tapi encode MiniLM satu kalimat pendek cuma ~10 ms di CPU,
  jadi penghematannya mungkin tidak berarti — **ukur dulu, jangan bangun dulu**.
- Utang teknis yang belum dicabut tetap berlaku kalau kerja dilanjutkan: lihat bagian GPU
  di bawah (FP64, `dX_last`, dll).

Semua di bawah garis ini adalah catatan teknis yang tetap benar dan tetap berguna — ia
mendokumentasikan bagaimana engine-nya dibangun dan diverifikasi, bukan status proyeknya.

---

## Ringkasan hasil — angka penting dalam satu layar

Rincian lengkap, termasuk vonis tiap dugaan dan pelajaran metodologis:
**[`HASIL_EKSPERIMEN.md`](HASIL_EKSPERIMEN.md)**

**Pretraining** (semua di `val_sederhana.txt`, jadi saling sebanding):

| Run | Korpus | Arsitektur | Tok/param | Val ppl |
|---|---|---|---|---|
| `sub_d256_L2` | 20 MB | d256 nl=1 | 2,3 | 34,1 |
| `sub_data200` | 200 MB | d256 nl=1 | 22,1 | 31,4 |
| `sub_penuh` | 659,7 MB | d256 nl=1 | 72,6 | 31,3 |
| `d512` | 659,7 MB | **d512** nl=1 | 28,5 | **29,9** |

    data 10x   (20 -> 200 MB)  : -7,9%     <- data masih membayar
    data 3,3x  (200 -> 660 MB) : -0,3%     <- data HABIS sebagai tuas
    parameter 2,5x (d256->d512): -4,5%     <- kapasitas ~15x lebih efektif

**Batas kemampuan** — tegas, bukan gradasi kesulitan:

    SATU teks -> label (rute, emosi, format) : 99%
    DUA teks  -> dihubungkan/dibandingkan    : ACAK di SEMUA konfigurasi
    mengarang kalimat baru                   : kata-salad

**Kualitas keluaran** (proporsi kata karangan, kosakata gabungan, 40 generasi/model —
satu-satunya ukuran yang sebanding lintas korpus, karena perplexity memakai validasi berbeda):

| Korpus latih | Kata karangan |
|---|---|
| prosa campuran (wiki+berita+LN) | 14,1% |
| subtitle | 8,5% |
| light novel saja | 6,6% (SERI dengan subtitle -- derau alat ukur ~1 poin) |

**Jumlah epoch tidak menolong** (satu-satunya perbandingan perplexity yang sah -- validasi
identik): LN 2 epoch = 30,9, LN 6 epoch satu cosine utuh = **30,5**, yaitu -1,3%, di bawah
ambang saturasi 2%. Kata karangan sepakat: 7,6% lawan 7,8% (0,14 sigma).

**Distribusi parameter tidak menolong** (11 Sep 2026): di `ln_saja`, 71,4% parameter ada di
tabel kosakata dan cuma 27,4% di blok transformer. `ln_vocab4k` menggeser itu — vocab
8000->4000, d_model 256->344, jumlah parameter praktis sama (−1,0%) tapi porsi transformer
naik ke 49,9%. Perplexity turun 28,7 -> 22,3 dan itu **menyesatkan** (vocab 4000 menebak dari
separuh jumlah kelas). Yang sebanding adalah **bit per byte**: 1,4034 lawan 1,4018, yaitu
**+0,11%** — praktis seri, dan kata karangan sepakat (8,3% lawan 8,0%, di bawah derau).
Ukur dengan `ukur_bpb.exe`, jangan dengan perplexity, setiap kali vocab berubah.

**PERINGATAN**: perplexity terbukti **3x** bergerak berlawanan dengan kemampuan tugas di
proyek ini — plus sekali lagi lintas vocab (28,7 -> 22,3 tanpa perbaikan nyata). Jangan
memilih checkpoint atau arsitektur berdasarkan perplexity.

---

## Status

- [x] **Step 1 -- BPE Tokenizer** (`tokenizer/bpe.hpp`, `bpe_cli.cpp`): byte-level BPE
      dari nol. Terverifikasi: round-trip encode/decode 100% cocok (5 sampel Indonesia),
      rasio kompresi 4.26x vs character-level (1.0x) di corpus toy, 4.53x di corpus
      Wikipedia asli. Versi awal naive (O(vocab_size x panjang_corpus)) makan 944.8
      detik (~16 menit) di corpus 5MB/vocab=8000. Dioptimasi jadi linked-list +
      incremental pair-count update (`tokenizer/verifikasi_optimasi.cpp`) -- sempat
      ketemu bug ASLI (bukan cuma tie-break) di merge #487: posisi pasangan yang
      overlap sama dirinya sendiri (run karakter berulang) diproses lewat
      `unordered_set` (urutan acak), padahal urutan kiri-ke-kanan itu WAJIB buat hasil
      yang benar. Fix: `std::sort` posisi sebelum diproses. Terverifikasi ulang: 1744
      merge identik persis sama versi naive, speedup 8.15x di skala uji 500KB.
- [x] **Step 2 -- Data prep Wikipedia ID** (`data_prep/extract_wikipedia_id.py`): streaming
      `wikimedia/wikipedia` (config `20231101.id`) lewat HuggingFace `datasets`, skip
      artikel stub (<500 karakter). Hasil: `data/corpus_id.txt`, 332 artikel, 5.03MB.
- [x] **Step 3 -- Engine performa OpenMP** (`engine/tensor.hpp`): 2 bug performa nyata
      ditemukan & diperbaiki lewat pengukuran (bukan asumsi):
      1. Threading naif di semua matmul bikin training toy-scale (D_MODEL=32) **11.8x
         LEBIH LAMBAT** (485s vs 41s) -- overhead spawn/sync thread jauh lebih besar
         dari kerjaan matrix kecil. Diperbaiki pakai threshold `if(besar)`.
      2. Threshold pertama (ukuran OUTPUT m*n) salah metrik -- di D_MODEL=256 masih ~0%
         speedup (145.87s vs 144.80s) karena parallel-for cuma di loop `i` yang dibatasi
         SEQ_LEN=25 (gak ikut membesar). Diperbaiki: `collapse(2)` di (i,j) + threshold
         pakai m*k*n (FLOP asli). Hasil akhir: **1.25x speedup nyata** di D_MODEL=256
         (160.82s -> 128.53s), perplexity bit-identik di semua percobaan (gradient check
         tetap ~1e-11 -- ini soal performa, bukan korektnya).
      3. Profiling run nyata (`engine/bench_train.cpp`, config vocab=8000/seq_len=64/
         n_layer=2) nemuin `cross_entropy_baris` sendirian makan **41%** waktu per chunk
         -- 512rb panggilan `exp()` (softmax ke vocab 8000) gak diparalelkan, plus
         closure backward-nya nyalin ulang vector 4MB per panggilan padahal gak perlu.
         Diperbaiki: parallel forward loop (threshold lebih rendah, dikalibrasi buat
         cost exp() yang lebih mahal dari FMA biasa) + capture by move. Hasil: waktu per
         chunk turun dari ~51ms ke ~35-37ms (**~1.4x**). Diverifikasi gradient check
         numerik di skala asli (`engine/gradcheck_ce.cpp`) -- cocok sampai ~1e-5 relatif
         di eps=1e-4, konsisten sama akurasi ~1e-11 yang dicek di skala kecil.
- [x] **Step 4 -- Arsitektur N-layer** (`engine/model.hpp`): `ModelTransformer` generalisasi
      dari 1 blok hardcoded jadi `std::vector<TransformerBlock>`. Regression check:
      N_LAYER=1 menghasilkan angka **BIT-IDENTIK** ke versi 1-blok asli (urutan RNG init
      disamain persis) -- bukti generalisasi gak merusak logika lama. N_LAYER=2/4 diuji:
      train loss membaik (6.1->5.5->5.3 perplexity) tapi val perplexity flat/sedikit
      naik (8.57->8.58->8.59) -- overfitting ringan yang EXPECTED (4x kapasitas, corpus
      toy 54rb karakter yang sama, belum discale up).
- [x] **Step 5 -- `train.cpp`**: gabungin BPE + engine N-layer + corpus Wikipedia asli
      jadi satu program training utuh. Run pertama (config n_layer=2, d_model=64,
      n_head=4, d_ff=128, seq_len=64, vocab=8000, 1.1 juta token training) selesai
      penuh 10 epoch dalam **~5508 detik (~91.8 menit)** setelah optimasi Step 1+3 di
      atas (proyeksi tanpa optimasi: ~136 menit). Loss latihan turun 7.39->5.35
      (perplexity 1612->210), loss validasi turun 7.06->6.19 (perplexity 1166->487) --
      konsisten turun tiap epoch, bukti training beneran belajar. Sample generate di
      epoch 10 udah mulai bentuk pola kalimat Indonesia yang koheren (tata bahasa masih
      kasar, wajar buat model sekecil ini).
- [x] **Step 6 -- Checkpoint save/load** (`engine/model.hpp`: `simpan_model`/`muat_model`,
      `generate.cpp`): pola sama kayak `NeuralNetLearning/09_transformer_chat/chat.cpp`
      -- dump biner mentah nilai tensor, urutan sama persis `daftar_parameter()`, header
      `ModelConfig` disimpan duluan biar `muat_model()` bisa alokasi ukuran yang benar
      sebelum ditimpa. Vocab BPE gak ikut disimpan di checkpoint (udah ditangani
      terpisah lewat `data/vocab_wiki.bpe`) -- `generate.cpp` validasi keduanya cocok
      sebelum jalan. `train.cpp` sekarang otomatis lanjutin dari checkpoint kalau ada
      (gak mulai dari nol tiap dijalankan ulang) dan nyimpen checkpoint tiap abis
      epoch. Diverifikasi: round-trip byte-identik (`engine/test_checkpoint_roundtrip.cpp`,
      49.908 elemen dicek, 0 beda) DAN end-to-end nyata (training singkat pakai config
      asli -> simpan -> `generate.exe` muat & generate teks dari prompt via argv, dua-duanya
      jalan bersih).

## File yang ada sekarang

```
tokenizer/bpe.hpp                       # BPE tokenizer (linked-list+incremental), header-only
tokenizer/bpe_cli.cpp                   # verifikasi standalone (round-trip + rasio kompresi)
tokenizer/verifikasi_optimasi.cpp       # naive vs optimasi: identik + speedup terukur
engine/tensor.hpp                       # autodiff engine + OpenMP (diverifikasi)
engine/model.hpp                        # ModelTransformer N-layer + checkpoint save/load (diverifikasi)
engine/benchmark_matmul.cpp             # micro-benchmark matmul + gradient check
engine/train_1block_regression.cpp      # baseline 1-blok (buat perbandingan)
engine/train_bigmodel_test.cpp          # baseline 1-blok di D_MODEL=256
engine/test_nlayer_regression.cpp       # regression check N_LAYER=1 vs baseline + N=2,4
engine/bench_train.cpp                  # profiling breakdown forward/loss/backward/optim per chunk
engine/bench_backward_split.cpp         # isolasi kontribusi output-layer vs blok Transformer
engine/gradcheck_ce.cpp                 # gradient check cross_entropy_baris di skala asli
engine/test_checkpoint_roundtrip.cpp    # verifikasi simpan_model/muat_model byte-identik
generate_util.hpp                       # generate_teks() + muat_file(), dipakai train_gpu.cu & generate.cpp
engine_gpu/train_gpu.cu                 # entry point training GPU -- JALUR PRODUKSI sekarang
engine_gpu/gpu_kernels.cuh              # kernel CUDA per-operasi (versi device dari tensor.hpp)
engine_gpu/gpu_transformer.cuh          # orkestrasi forward/backward/optimizer GPU + checkpoint I/O
generate.cpp                            # entry point generate teks dari checkpoint, standalone.
                                        #   argv: [prompt] [n_token] [checkpoint] [vocab]
eval_checkpoint.cpp                     # ukur loss/perplexity validasi sebuah checkpoint (buat banding)
ukur_bpb.cpp                            # BIT PER BYTE -- satu-satunya ukuran mutu yang sebanding
                                        #   antar vocab berbeda. WAJIB dipakai kalau vocab berubah
tokenizer/latih_vocab.cpp               # melatih vocab BPE ukuran bebas (dipakai menguji rebalance
                                        #   vocab 8000 -> 4000); sumber latih harus tetap corpus_id.txt
diag_loss_posisi.cpp                    # loss per posisi token -- menguji apakah konteks dipakai.
                                        #   CATATAN: metrik "jenuh"-nya terbukti didominasi derau,
                                        #   angkanya sudah dicabut; loss per kelompok posisi tetap sah
nilai_teks.py                           # mutu teks dari LOG training (kata karangan, 3-gram ulang).
                                        #   terbatas: cuma 1 contoh per epoch tersedia di log
banding_karangan.py                     # mutu teks dengan sampel MEMADAI -- membangkitkan sendiri
                                        #   40 prompt identik untuk tiap model yang dibandingkan
jalankan_lokal.py                       # REGISTRI EKSPERIMEN + peluncur terlepas-terminal.
                                        #   tiap entri punya catatan KENAPA run itu dijalankan
```

### `data_prep/` — 16 pembangun korpus

Tiap berkas berkomentar tebal di kepalanya: bukan cuma apa yang dibangun, tapi dugaan apa
yang sedang diuji dan kenapa bentuk korpusnya begitu.

```
# --- korpus pretraining (bahasa umum) ---
extract_wikipedia_id.py            # Wikipedia ID -> data/corpus_id.txt (dibatasi 5 MB)
extract_wikipedia_id_tambahan.py   # artikel SESUDAH batas 5 MB yang dipakai corpus_id.txt
buat_korpus_sederhana.py           # korpus Indonesia dari OpenSubtitles -- uji hipotesis TinyStories.
                                   #   SUMBER ATURAN: bersihkan()/layak()/berbahasa_inggris()
                                   #   diimpor builder lain supaya aturan tidak bisa menyimpang
buat_korpus_besar.py               # versi BESAR korpus subtitle; satu-satunya yang berubah:
                                   #   JUMLAH DATA (20 MB -> 200 MB -> 659,7 MB)
buat_korpus_prosa.py               # korpus PROSA (Wikipedia + berita) sebagai LAWAN subtitle.
                                   #   tahan putus, dedup lewat hash, val dipisah per-hash
buat_korpus_ln.py                  # light novel terjemahan (PDF+EPUB) -> potongan prosa naratif.
                                   #   watermark dibuang 2 mekanisme, val ditahan per-volume utuh
buat_split_acak.py                 # split train/validasi yang BENAR: val acak, DI LUAR wilayah terlatih

# --- korpus tahap 2 (perilaku Alice) ---
buat_korpus_dialog.py              # dialog bertanda giliran dari subtitle -- bahan tahap 2a
buat_korpus_alice.py               # dataset spesialis Alice (JSONL) -> korpus dialog -- tahap 2b
buat_korpus_alicebrain.py          # korpus GABUNGAN: semua perilaku sekaligus dalam satu model
buat_korpus_alicebrain2.py         # v2 -- jalur ngobrol diubah dari MENGARANG jadi MEMILIH

# --- korpus uji kemampuan (tiap satu memisahkan satu dugaan) ---
buat_korpus_rute.py                # PERUTEAN -- mengukur fungsi INTI AliceBrain langsung
buat_korpus_uji_relevansi.py       # memisahkan batas KAPASITAS dari batas DATA
buat_korpus_cocok.py               # PENCOCOKAN MAKNA -- "kurang data tugas" vs "tak punya representasi"
buat_korpus_yatidak.py             # YA/TIDAK -- "tak bisa membandingkan" vs "tak bisa mengindeks"

# --- bank kalimat (dipakai Project Alice, bukan AliceBrain) ---
buat_bank_ngobrol.py               # bank kalimat Alice dikelompokkan per MAKSUD percakapan
```

### Dokumen

```
README.md                          # berkas ini
HASIL_EKSPERIMEN.md                # SEMUA angka, vonis tiap dugaan, pelajaran metodologis
RENCANA_PERBAIKAN.md               # perbaikan desain & efisiensi yang belum dikerjakan
log_*.txt                          # log training mentah, semua run, tidak pernah dihapus --
                                   #   sumber kebenaran untuk tiap angka di HASIL_EKSPERIMEN.md
```

### Data

```
data/vocab_wiki.bpe                # vocab BPE (8.000 token) hasil training di corpus Wikipedia.
                                   #   DIPAKAI SEMUA RUN tanpa kecuali -- jadi perbandingan antar
                                   #   korpus tidak terganggu perbedaan tokenisasi
data/vocab.bpe                     # vocab BPE corpus toy (Pelajaran 05), historis
data/corpus_id.txt                 # corpus Wikipedia ID asli, 5,03 MB, 332 artikel
data/train_sederhana.txt           # subtitle 20 MB   (+ val_sederhana.txt, TIDAK PERNAH diubah)
data/train_200mb.txt               # subtitle 200 MB
data/train_besar.txt               # subtitle 659,7 MB, 208,8 juta token
data/train_prosa200.txt            # prosa campuran 200 MB (+ val_prosa.txt)
data/train_ln.txt                  # light novel 90,9 MB (+ val_ln.txt)
data/*.tok                         # cache token BPE; header simpan ukuran sumber + ukuran vocab,
                                   #   jadi cache basi ditolak otomatis
checkpoints/model_<eksperimen>.bin          # bobot "terbaik" menurut loss validasi
checkpoints/model_<eksperimen>_terakhir.bin # bobot epoch TERAKHIR -- sering ini yang benar,
                                            #   lihat peringatan perplexity di atas
checkpoints/model_<eksperimen>_state.bin    # state resume: momentum Adam, posisi jadwal lr, RNG
```

## Status keseluruhan

Semua 6 step dari rencana Fase 1 sudah selesai dan terverifikasi dengan angka nyata (lihat
plan file buat rencana lengkap, termasuk Fase 2 -- distillation dari Alice -- yang sengaja
di luar scope ini).

## Skema GROWING (bukan fixed n_layer dari nol) — dipakai `train_gpu.cu`

Eksperimen growing-layer (`train_growing_test.cpp` di corpus toy, `train_growing_real.cpp`
di corpus Wikipedia asli, lihat riwayat sesi) nemuin varian **growing tanpa-freeze**
(mulai 1 block, tambah block ke-2 di tengah training, SEMUA block tetap trainable terus
-- gak ada freeze) konsisten MENANG lawan fixed n_layer=2 dari nol, di 2 seed independen,
dengan parameter akhir & total epoch budget yang SAMA:

| Seed | Fixed (val perplexity) | Growing (val perplexity) | Selisih |
|---|---|---|---|
| Run asli (random) | 497.2 | 441.4 | ~11.2% lebih rendah |
| Seed 42 (verifikasi) | 481.7 | 434.1 | ~9.9% lebih rendah |

Berdasar ini, resep default jadi growing: 2 ronde (5 epoch/ronde, total 10
epoch -- sama kayak budget fixed sebelumnya), ronde 1 latih 1 block dari nol, ronde 2
tambah block ke-2 + reinit readout (`ln_akhir`/`W_out`/`b_out`), TANPA freeze block lama.
Checkpoint (`ModelConfig.n_layer` di dalamnya) dipakai buat tau lagi di ronde berapa pas
resume. **Belum diuji di kedalaman >2 block** -- kalau nanti di-scale up, growing vs fixed
perlu diuji ulang di skala itu, gak otomatis masih menang.

Pemakaian `generate.cpp` setelah ada checkpoint:
```
./generate.exe "prompt awal" 80
```

## JALUR PRODUKSI SEKARANG: GPU (`train_gpu.exe`) — sejak 19 Agustus 2026

Training produksi **sudah pindah dari CPU ke GPU**. Riwayat & bukti lengkapnya ada di
bagian GPU di bawah; ringkasnya:

| | CPU (`train.exe`, sudah dihapus) | GPU (`train_gpu.exe`) |
|---|---|---|
| Kecepatan | 31,5 ms/chunk | **21,0 ms/chunk (~1,5x)** |
| Training produksi penuh | ~1,3 jam | **55 menit (terukur)** |
| Val perplexity (resep sama, seed 42) | 434,1 | **432,4** |

Build & pakai (dijalankan DARI ROOT AliceBrain):
```
# build (butuh CUDA toolkit + MSVC sebagai host compiler nvcc)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
nvcc -O2 -std=c++17 engine_gpu/train_gpu.cu -o train_gpu.exe

# pakai: [seed] [path_checkpoint] [adagrad|adam]
./train_gpu.exe 42 checkpoints/model.bin adagrad
```

Checkpoint-nya **format identik** dengan skema `simpan_model()` — `generate.exe` (build g++
dari `generate.cpp`) membaca checkpoint hasil training GPU apa adanya, sudah diuji.

### Arsitektur sekarang: weight tying + rebalance (19 Agu 2026)

`vocab=8000, d_model=96, n_head=4, d_ff=384, seq_len=64, n_layer=2` → **1.005.248 parameter**,
val perplexity **353,7**, resep **AdamW + cosine decay** (default `train_gpu.exe`).

Dua perubahan yang membawanya ke sana (detail di [RENCANA_PERBAIKAN.md](RENCANA_PERBAIKAN.md)):
- **Weight tying** — `W_out` dihapus, proyeksi keluaran memakai transpos `emb_karakter`.
  Menghemat 512.000 parameter. Sendirian kualitasnya turun 3,9%, tapi tujuannya membebaskan
  anggaran.
- **Rebalance** — anggaran itu dipindah ke `d_model` (64→96) dan `d_ff` (128→384). Porsi
  Transformer naik dari 6% ke 22%.

- **Optimizer Adam + cosine decay** — AdaGrad diganti Adam dengan peluruhan lr (warmup 100
  langkah lalu cosine sampai 0,05× per ronde). Adam dengan lr KONSTAN justru lebih buruk
  (404,5); yang menentukan adalah peluruhannya.

| Tahap | Parameter | Val perplexity |
|---|---|---|
| Era fixed n_layer (arsip) | — | 497,2 |
| Asli (d_model=64, AdaGrad) | 1.102.656 | 432,4 |
| + weight tying saja | 590.656 | 449,1 |
| + rebalance d_model=96/d_ff=384 | 1.005.248 | 394,1 |
| + Adam & cosine decay | 1.005.248 | 376,1 |
| + simpan checkpoint terbaik | 1.005.248 | 370,6 |
| **+ weight decay (AdamW)** | **1.005.248** | **353,7** |

Resep bisa dipilih: `./train_gpu.exe [seed] [checkpoint] [adagrad|adam|adam_cosine]`
(default `adam_cosine`). Ketiganya sudah diuji produksi penuh, angkanya di
RENCANA_PERBAIKAN.md.

Checkpoint dipisah dua: `model.bin` = model TERBAIK (dipakai produksi & `generate.exe`),
`model_terakhir.bin` = epoch terakhir (dipakai resume). Overfitting sudah jauh berkurang
sesudah weight decay (kenaikan val di epoch akhir turun dari 1,2% ke 0,3%), tapi jurang
train/val masih 2,49x — `wd` belum disetel, lihat RENCANA_PERBAIKAN.md.

**Format checkpoint BERUBAH** karena weight tying (tidak ada lagi `W_out`). Checkpoint lama
tidak bisa dimuat — dan ini perubahan arsitektur, bukan sekadar format, jadi tidak bisa
dikonversi. `muat_model()` sekarang memeriksa ukuran file dan menolak dengan pesan jelas,
bukan diam-diam memuat data yang bergeser.

Arsip: `model_pretying_ppl432.bin` (arsitektur lama, 432,4) dan
`model_cpu_20260817_ppl497.bin` (era fixed n_layer, 497,2). Keduanya tidak bisa dimuat
kode saat ini, disimpan sebagai catatan hasil.

**Trainer CPU (`train.cpp`/`train.exe`) SUDAH DIHAPUS** (20 Agu 2026) — dia tertinggal jauh
(masih AdaGrad, tidak ikut perbaikan A5/A6/A7) dan produksi sudah sepenuhnya di GPU.

**Tapi ENGINE CPU (`engine/tensor.hpp`, `engine/model.hpp`) TETAP ADA dan WAJIB ADA** —
jalur GPU bergantung padanya, bukan sekadar warisan:
- `gpu_transformer.cuh` memakai `ModelTransformer`/`TensorPtr` dan `simpan_model()`/
  `muat_model()` — inilah yang menjamin format checkpoint identik
- `generate.exe` (generate teks produksi) sepenuhnya CPU
- `eval_checkpoint.exe` (alat ukur perplexity) sepenuhnya CPU
- `generate_util.hpp` dipakai `train_gpu.cu` tiap epoch untuk contoh teks

Jadi "produksi pindah ke GPU" berarti TRAINING-nya di GPU; inferensi, checkpoint I/O, dan
pengukuran masih lewat engine CPU.

Bandingkan kualitas dua checkpoint kapan saja:
```
g++ -O2 -std=c++17 -fopenmp eval_checkpoint.cpp -o eval_checkpoint.exe
./eval_checkpoint.exe checkpoints/model.bin
```

Rencana perbaikan berikutnya (weight tying, cabut sisa FP64, efisiensi memori, dll)
ada di [RENCANA_PERBAIKAN.md](RENCANA_PERBAIKAN.md).

## GPU (CUDA) -- riwayat: dari gagal, migrasi MSVC, sampai jadi jalur produksi

Percobaan pertama (shim CUDA lewat MinGW g++) kebentur dinding teknis: `nvcc` di Windows
WAJIB MSVC sebagai host compiler, campuran MinGW+MSVC bikin simbol runtime C++11 gak bisa
diresolve. Solusinya: migrasi SELURUH proyek ke MSVC (`build_msvc.ps1`, `/openmp` classic --
3 loop `collapse(2)` di `tensor.hpp` di-flatten jadi index gabungan div/modulo, diverifikasi
bit-identik lawan versi lama di g++ DAN MSVC di 4 skala termasuk skala produksi asli).
Migrasi ini BERHASIL -- shim GPU akhirnya link bersih, korektnes terverifikasi (trajectory
loss GPU vs CPU 5 epoch, selisih maks ~0.5%, sehat).

**Tapi hasil akhirnya**: `vcomp`/`libomp` (runtime OpenMP MSVC) genuinely ~1.46x kurang
efisien dari `libgomp` (GNU) buat workload training ini, di mesin ini -- GPU nolong (MSVC+GPU
lebih cepat dari MSVC CPU-only, 43.0s vs 47.9s buat 1000 chunk skala produksi) tapi gak
cukup nutup kerugian pindah compiler. **g++ CPU-only tetap tercepat keseluruhan** (32.8s).

**Temuan skala** (dipicu pertanyaan "apa GPU makin unggul di model lebih besar?" --
TERGANTUNG dimensi yang membesar, karena cuma `W_out` yang di-GPU):
- Vocab 4x (8000->32000): GPU **nyaris menang** (10.78s vs g++ 10.96s) -- `W_out`
  (satu-satunya yang di-GPU) jadi makin dominan porsi kerjanya.
- Model 4x (d_model 64->256, n_layer 2->4): GPU **makin kalah** (31.22s vs g++ 24.31s,
  1.28x) -- matmul lain (QKV/attention/FFN, TETAP CPU) ikut membesar, gak ikut untung GPU.

**Keputusan (waktu itu, sudah tidak berlaku)**: produksi tetap pakai `train.exe` (g++ CPU-only). Migrasi MSVC + GPU
disimpan (`engine_gpu/`, `build_msvc.ps1`, `tensor.hpp` yang udah portable ke MSVC) sebagai
investasi kalau nanti AliceBrain di-scale lewat vocab yang jauh lebih besar.

### Update: GPU full-residency -- ping-pong host<->device TERBUKTI jadi biang overhead

Pertanyaan lanjutan: kenapa GPU AliceBrain gak seunggul GPU di Gemma2/Qwen? Dugaan: integrasi
GPU sebelumnya PARSIAL (cuma `W_out`), jadi tiap chunk training bolak-balik CPU<->GPU
(ping-pong) buat SATU operasi doang, sisanya (QKV/attention/FFN) tetap CPU. Diagnostik cepat
(`engine_gpu/diag_ping_pong.cu`, bentuk `W_out` produksi asli, 1000 iterasi, diulang 3x)
mecah waktu 1 panggilan GPU jadi 3 kategori -- hasilnya KONSISTEN: transfer H2D/D2H ~57%,
konversi presisi ~9%, compute kernel asli cuma ~33%. Ping-pong emang dominan.

Solusi: port SELURUH forward+backward+adagrad ke GPU (`engine_gpu/gpu_kernels.cuh` +
`gpu_transformer.cuh`) -- weight tinggal permanen di device, host cuma upload token/target id
(int, kecil) di awal chunk & download loss (scalar) di akhir, gak ada transfer lain di tengah.
Float end-to-end (bukan double) -- gak ada lagi tax konversi per-operasi juga.

Verifikasi bertahap: (1) 31/31 kernel individual LOLOS dibandingin ke CPU (`tensor.hpp`)
langsung, (2) trajectory training nyimpang lebih dari target (18% di epoch 5) -- didiagnosis
BUKAN bug (forward & gradient mentah cocok ~1e-6 relatif ke CPU), tapi efek numerik AdaGrad's
langkah pertama yang ≈`lr*sign(grad)` -- sensitif ke pembalikan tanda gradient yang nyaris nol
(banyak terjadi di `W_out` karena softmax awal nyaris uniform), diperparah karena SEKARANG
seluruh pipeline float32 (bukan cuma `W_out` kayak sebelumnya).

**Hasil benchmark (1000 chunk, skala produksi vocab=8000/d_model=64/n_layer=2, diukur 3x)**:

| Varian | Waktu |
|---|---|
| **GPU full-residency** | **~19.5 detik** |
| g++ CPU-only (produksi sekarang) | 32.8 detik |
| MSVC + GPU (W_out doang) | 43.0 detik |

**GPU full-residency ~1.68x lebih cepat dari g++ CPU-only** -- dugaan ping-pong TERBUKTI benar,
dan begitu dihilangin GPU akhirnya menang telak.

**Tapi validasi kualitas training gagal**: dilatih pakai resep produksi PERSIS (corpus 5.3MB
penuh, 2 ronde x 5 epoch, CPU vs GPU bersamaan seed sama) -- CPU belajar normal (val
perplexity 1078 -> 549 sepanjang Ronde 1), **GPU STAGNAN TOTAL** (val perplexity nyaris gak
bergerak, 3751 -> 3754, sepanjang 82 ribu langkah). 3 upaya perbaikan presisi berbeda dicoba
(akumulasi reduction double, jalur residual double, W_out sepenuhnya double -- yang terakhir
divalidasi ulang di skala penuh) -- SEMUA gagal mengubah gejala ini sama sekali. Pola gagal
yang konsisten ini justru jadi sinyal: bukan kebocoran presisi sederhana yang bisa ditambal,
kemungkinan besar training dengan optimizer adaptif (AdaGrad) itu chaotic terhadap presisi
numerik, atau ada mekanisme lain (akumulator AdaGrad tumbuh beda antara CPU/GPU lewat ribuan
langkah) yang butuh instrumentasi baru buat dibuktikan -- di luar cakupan sesi ini.

### Bug `dX_last`: akar masalah training GPU -- KETEMU & DIPERBAIKI

Sempat ada gejala: GPU training mentok total di perplexity ~4000 (vocab 8000, cuma sedikit
lebih baik dari tebakan acak) sementara CPU terus membaik sampai ppl 720 dan seterusnya.
Diinvestigasi lewat 5 kategori upaya (4 presisi bertingkat -- reduction sum, jalur residual,
W_out full double, master-copy semua parameter sesuai paper NVIDIA arXiv:1710.03740; plus
stabilitas training -- warmup, gradient clipping, Adam gantiin AdaGrad, batching) -- SEMUA
gagal, dan sempat disimpulkan (KELIRU) sebagai "chaos numerik yang gak bisa ditambal".

**Akar sebenarnya: BUG.** `m.dX_last` (gradient masuk ke blok transformer terakhir) gak
pernah dinolkan di awal `gpu_backward()`, padahal kernel layernorm-backward nulis ke situ
pakai `+=`. Akibatnya SELURUH transformer block + embedding nerima **jumlah gradient dari
SEMUA langkah training sebelumnya**, bukan gradient langkah itu -- cuma `W_out`/`b_out`/
`ln_akhir` yang selamat (dihitung sebelum titik itu), makanya model masih bisa belajar
sedikit (kira-kira statistik unigram) lalu berhenti total. Fix: satu baris
`gpu_zero_d(m.dX_last, ...)`. Sekalian dibersihin `blk.mask_grad_scratch` (masalah sejenis,
gak dibaca jadi gak ngerusak hasil, tapi tumbuh tanpa batas sampai bisa jadi inf).

**Hasil sesudah fix**: CPU vs GPU **selisih 0,0000%** sepanjang 5 epoch (identik sampai
batas presisi float). Uji panjang data unik penuh (18.303 chunk) -- plateau hilang total,
GPU melacak CPU nyaris sempurna: langkah 1600 GPU 6,581166 vs CPU 6,579793; langkah 2200
GPU 6,300400 (sebelum fix: mentok ~8,27 sejak langkah 400).

**Pelajaran metodologis**: 31/31 unit test per-kernel DAN verifikasi gradient satu langkah
(~1e-6) SEMUA LOLOS meski ada bug fatal ini -- karena keduanya cuma nguji SATU langkah dari
state bersih. Bug yang melibatkan state numpuk lintas langkah butuh verifikasi MULTI-LANGKAH
(bandingin trajectory ke referensi tepercaya). Dan: kalau bukti nunjukin "berhenti belajar
TOTAL" (bukan "belajar tapi beda"), itu sinyal BUG -- dua trajectory chaotic tetap sama-sama
turun.

### Benchmark bersih GPU vs CPU (sesudah fix)

`bench_clean_cpu.cpp` (WAJIB g++ -O2 -fopenmp, toolchain produksi) vs `bench_clean_gpu.cu`
(nvcc) -- beban IDENTIK, 1000 chunk + 50 pemanasan, 3 run DISELANG-SELING CPU/GPU biar
kondisi termal setara. Angka kondisi stabil (run3):

| Resep | CPU g++ (20 thread) | GPU | Rasio |
|---|---|---|---|
| AdaGrad (produksi sekarang) | 31,5 ms/chunk | 21,0 ms/chunk | **1,50x** |
| Adam + batching K=8 | 29,2 ms/chunk | 19,2 ms/chunk | **1,52x** |

**~1,5x**, konsisten dua resep & sejalan sama benchmark 1,68x sebelumnya. (Angka "6,4x"
yang sempat disebut SALAH -- binary CPU pembandingnya dikompilasi lewat nvcc tanpa flag
OpenMP jadi single-thread.) CPU run3 (31,5) terkonfirmasi silang sama pengukuran cepat
terpisah (31,6) dan angka historis produksi (32,8).

**Estimasi training produksi penuh**: CPU ~1,3 jam, GPU ~50 menit (hemat ~30 menit).

### `train_gpu.exe` -- entry point training GPU setara produksi

`engine_gpu/train_gpu.cu` -- entry point training (resep, urutan langkah, format
checkpoint, contoh teks tiap epoch sama), tapi forward+backward+optimizer di GPU.
Dijalankan DARI ROOT AliceBrain:

```
./train_gpu.exe [seed] [path_checkpoint] [adagrad|adam]
```

Resep `adagrad` = resep lama (lr 0,05, tanpa batching/clip) -- ini yang
dipakai buat benchmark apple-to-apple. Resep `adam` = Adam lr 1e-3 + gradient accumulation
K=8 + warmup + clip (kualitas lebih bagus di eksperimen, tapi beda resep -- jangan dicampur
pas benchmark).

Tiga fitur produksi yang tadinya belum ada, sekarang lengkap:
- **Growing multi-ronde** -- block baru + reinit readout di-init di sisi CPU pakai rng yang
  konsisten lalu di-upload; state optimizer SEMUA parameter direset di batas ronde.
- **Checkpoint** -- bobot diunduh ke `ModelTransformer` CPU lalu ditulis pakai
  `simpan_model()` yang SUDAH ADA, jadi formatnya DIJAMIN identik & bisa saling tukar sama
  checkpoint lama.
- **Generate teks** -- pakai `generate_teks()` yang sudah terverifikasi (butuh panjang
  jendela variabel + sampling; nulis ulang di GPU beresiko beda halus sementara untungnya
  nol -- cuma 60 token sekali per epoch).

Diverifikasi `engine_gpu/test_gpu_produksi_smoke.cu` -- **10/10 lolos**: round-trip
upload/download persis (beda 0,0), checkpoint round-trip lewat `muat_model()` produksi
persis (beda 0,0, 1-block DAN 2-block), resume dari checkpoint persis, growing jalan &
loss turun, generate menghasilkan teks. Pakai checkpoint sementara sendiri -- gak nyentuh
`checkpoints/model.bin`.

**Status**: jalur GPU terbukti BENAR (identik CPU), ~1,5x lebih cepat, dan fiturnya lengkap.

**Status akhir (diperbarui 11 Sep 2026)**: `train_gpu.exe` SUDAH menjadi jalur produksi sejak
19 Agustus 2026, dan seluruh eksperimen sejak itu dijalankan dengannya. Paragraf lama yang
menyebut "produksi masih `train.exe` sampai benchmark penuh dijalankan" sudah dicabut —
benchmark itu sudah dijalankan, dan hasilnya ada di bagian "Benchmark bersih GPU vs CPU".
