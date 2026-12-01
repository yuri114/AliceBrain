"""Peluncur & pemantau training LOKAL (Windows) -- pengganti helper Colab.

KENAPA ADA
----------
Run lokal berdurasi 20-45 jam. Menjalankan `train_gpu.exe` langsung di terminal
mengunci terminal itu selama run, dan menutup jendelanya = matinya training.
Skrip ini melepas prosesnya (DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP) supaya
terminal bebas dan training selamat dari tertutupnya jendela maupun logout.

Itu peran yang sama dengan `nohup` di Colab, dan pelajarannya sama: yang
mematikan run panjang hampir selalu hal di luar training itu sendiri.

CARA PAKAI
----------
    python jalankan_lokal.py daftar              # eksperimen apa saja yang siap
    python jalankan_lokal.py mulai d160_40       # luncurkan (terminal langsung bebas)
    python jalankan_lokal.py status              # jalan/tidak, sudah epoch berapa
    python jalankan_lokal.py pantau d160_40      # ikuti log; Ctrl-C AMAN, training terus
    python jalankan_lokal.py log d160_40         # header + ekor log, sekali lihat
    python jalankan_lokal.py henti               # hentikan training yang jalan
    python jalankan_lokal.py henti_di_titik_aman d160_40   # auto-stop di titik aman
    python jalankan_lokal.py hasil               # bandingkan semua checkpoint

RESUME PER-EPOCH (sejak 29 Agt 2026): `henti` AMAN kapan saja. train_gpu menyimpan
`<ckpt>_state.bin` tiap epoch berisi momentum Adam, posisi jadwal lr, dan val
terbaik -- jadi `mulai` melanjutkan dari epoch berikutnya, bukan mengulang ronde.
Terverifikasi: run yang dipotong lalu dilanjut menghasilkan angka yang sama dengan
run utuh dalam 0,04-0,34%, yaitu di dalam derau atomicAdd yang memang selalu ada.
Artinya training bisa dicicil per malam, tidak perlu laptop menyala nonstop.
"""
import os
import re
import subprocess
import sys
import time

AKAR = os.path.dirname(os.path.abspath(__file__))
VAL = "data/val_bersih80.txt"          # default: set validasi Wikipedia yang bersih
# Eksperimen boleh menimpanya lewat kunci "val" -- korpus dengan DISTRIBUSI berbeda
# wajib punya set validasi dari distribusi yang sama, kalau tidak angkanya tak berarti.

# Argumen train_gpu.exe:
#   seed ckpt resep wd epoch/ronde puncak seq_len ? tambahan_mb d_model d_ff train val
# tambahan_mb DIABAIKAN saat file train/val eksplisit diberikan -- diisi 0.
EKSPERIMEN = {
    "d160_40": dict(dm=160, dff=640, nl=2, train="data/train_bersih40.txt", epoch=16,
                    catatan="SUDAH: 80,9. Pembanding model_data40 (87,3)"),
    "L4_40":   dict(dm=160, dff=640, nl=4, train="data/train_bersih40.txt", epoch=8,
                    catatan="KEDALAMAN, total epoch setara. ~22 jam. Lawan d160_40 (80,9)"),
    "L4_40p":  dict(dm=160, dff=640, nl=4, train="data/train_bersih40.txt", epoch=16,
                    catatan="kedalaman, epoch/ronde penuh. ~45 jam. Paling bersih tapi mahal"),
    "d192_40": dict(dm=192, dff=768, nl=2, train="data/train_bersih40.txt", epoch=16,
                    catatan="LEBAR, bukan dalam. ~21 jam. Lawan d160_40 (80,9)"),
    "d160_80": dict(dm=160, dff=640, nl=2, train="data/train_bersih80.txt", epoch=16,
                    catatan="korpus 80 MB. ~33 jam. Pembanding model_data80 (79,2)"),
    # --- uji hipotesis TinyStories: model SAMA, data lebih sederhana ---
    "sub20":   dict(dm=160, dff=640, nl=2, train="data/train_sederhana.txt", epoch=16,
                    val="data/val_sederhana.txt",
                    catatan="SUDAH: ppl 32,5, kalimat Indonesia UTUH. Korpus versi kotor (ada bocor Inggris)"),
    "sub20_L4": dict(dm=160, dff=640, nl=4, train="data/train_sederhana.txt", epoch=8,
                     val="data/val_sederhana.txt",
                     catatan="*** ACUAN *** val 31,8 | kata sah 89,4% | 2,54 jt param"),
    # --- kandidat berikutnya, semua dibandingkan ke sub20_L4 (31,8) ---
    "sub60_L4": dict(dm=160, dff=640, nl=4, train="data/train_sederhana60.txt", epoch=8,
                     val="data/val_sederhana.txt",
                     catatan="DATA 3x (60MB). ~30 jam. Uji apakah korpus masih tuas"),
    "sub20_L4e": dict(dm=160, dff=640, nl=4, train="data/train_sederhana.txt", epoch=16,
                      val="data/val_sederhana.txt",
                      catatan="EPOCH 2x, data & kedalaman sama. ~20 jam. Uji apakah epoch masih tuas"),
    "sub20_d256": dict(dm=256, dff=1024, nl=4, train="data/train_sederhana.txt", epoch=8,
                       val="data/val_sederhana.txt",
                       catatan="LEBAR 160->256 (~5,2 jt param). ~16 jam. Uji lebar vs dalam"),
    # --- berbasis SATURASI: kedalaman tumbuh saat siklus berhenti membaik, bukan
    #     setelah jumlah epoch tetap. Durasinya TIDAK bisa diperkirakan di muka --
    #     bergantung berapa siklus yang dibutuhkan tiap kedalaman (1-4).
    "sub_sat": dict(dm=160, dff=640, nl=4, train="data/train_sederhana.txt", epoch=8,
                    val="data/val_sederhana.txt", siklus=4, ambang=0.02,
                    catatan="*** ACUAN *** val 31,4 | kata sah 94,3% | peta batas kedalaman lengkap"),
    # --- LEBAR di kedalaman 2. Kenapa berhenti di kedalaman 2: peta sub_sat menunjukkan
    #     kedalaman 1->2 memberi -10,5%, sisanya cuma ~1,4%. Kenapa mode saturasi dipakai
    #     lagi: d_model=256 wilayah BARU, batas-batas di peta itu tidak berlaku lagi.
    #     Pembandingnya d160 kedalaman 2 = 32,3 -- HANYA lebar yang berbeda.
    "sub_d256_L2": dict(dm=256, dff=1024, nl=2, train="data/train_sederhana.txt", epoch=8,
                        val="data/val_sederhana.txt", siklus=4, ambang=0.02,
                        catatan="LEBAR 160->256 di kedalaman 2. Lawan 32,3. ~25 jam"),
    # --- DATA, bukan arsitektur. Korpus 20 -> 200 MB (6,6 -> 64 juta token), model
    #     PERSIS sama dengan yang menghasilkan 34,1 (d256, kedalaman 1). Alasan:
    #     6,6 juta token untuk 2,88 juta parameter cuma 2,3 token/parameter, sedangkan
    #     titik impas Chinchilla ~20 -- selama ini model dibesarkan sambil data ditahan.
    #
    #     KENAPA 2 EPOCH, BUKAN 8. Di korpus 20 MB, 8 epoch = 413.544 langkah. Di 200 MB,
    #     1 epoch saja sudah 500.973 langkah. Jadi angka val di AKHIR EPOCH 1 adalah
    #     pembanding yang nyaris setara-langkah untuk 34,1 (beda 21%, data 9,7x), dan
    #     epoch 2 menunjukkan tambahannya. Satu run, dua bacaan.
    #
    #     nl=1 (bukan 2) supaya kedalamannya sama persis dengan sumber angka 34,1 --
    #     hanya JUMLAH DATA yang berbeda. Validasi tetap val_sederhana.txt yang sama.
    "sub_data200": dict(dm=256, dff=1024, nl=1, train="data/train_200mb.txt", epoch=2,
                        val="data/val_sederhana.txt", siklus=1, ambang=0.02,
                        catatan="DATA 20->200MB, kedalaman 1. Lawan 34,1. ~10,5 jam"),
    # --- ISI KORPUS sebagai tuas: prosa yang maknanya utuh lawan subtitle yang tidak ---
    #     Enam dugaan yang sudah tersingkir untuk batas kemampuan model SEMUANYA mengubah
    #     SKALA (data 500x, ukuran 2,5x, konteks, gradien 12x, kekuatan sinyal, kedalaman).
    #     Tidak satu pun mengubah ISI korpus. Itu sumbu yang belum pernah diuji.
    #
    #     Dugaan (dari user): subtitle sistematis membuang rujukannya -- "Lihat itu!"
    #     dijelaskan oleh layar, tidak pernah oleh teks. Model dilatih menebak kata yang
    #     groundingnya tak pernah diberikan. Terukur: deiksis subtitle 3,96 per 100 kata,
    #     korpus prosa ini 1,91 -- separuhnya.
    #
    #     Komposisi (200,1 MB): Wikipedia 90,7 MB + berita 90,1 MB + light novel 20,1 MB.
    #     Light novel dimasukkan karena satu-satunya sumber PROSA NARATIF BERDIALOG; wiki
    #     dan berita dua-duanya ekspositoris. Teks web SENGAJA TIDAK dipakai walau volumenya
    #     berlimpah: terukur 9,0% dokumen kena penyaring spam judi, dan memasukkannya berarti
    #     mengubah DUA hal sekaligus (isi DAN kebersihan) sehingga hasil buruk tak bisa
    #     ditelusuri sebabnya.
    #
    #     Vocab TIDAK dilatih ulang: data/vocab_wiki.bpe memang sudah dilatih di korpus
    #     Wikipedia, jadi vocab yang sama dipakai di kedua sisi dan perbandingannya bersih.
    #     51-64 juta token = 17,8-22,3 token/param, praktis sama dengan sub_data200 (22,1),
    #     jadi tidak ada sisi yang kelaparan data.
    #
    #     PENILAIANNYA BUKAN PERPLEXITY. val_prosa.txt berasal dari distribusi yang berbeda
    #     dari val_sederhana.txt, jadi angkanya TIDAK sebanding dengan 34,1/31,4/31,3/29,9 --
    #     korpus yang lebih kaya bahkan menghasilkan perplexity lebih TINGGI. Yang dibandingkan
    #     adalah TEKS YANG DIBANGKITKAN, berdampingan dengan model_sub_data200.bin, prompt
    #     sama, dinilai mata. Perplexity sudah tiga kali bergerak berlawanan dengan kemampuan.
    #     SIKLUS DINAIKKAN 1 -> 3 (9 Sep 2026), atas usulan user. Alasannya berdasar data,
    #     bukan firasat:
    #       - Penurunan val antar epoch di run pertama JAUH lebih curam daripada korpus
    #         subtitle: prosa 103,9 -> 57,6 (-44,6%), subtitle 44,2 -> 31,4 (-29,0%),
    #         di jadwal cosine yang identik. Trainingnya dipotong saat masih menanjak.
    #       - Catatan rancangan di train_gpu.cu sudah merekam dari run sub20_L4 bahwa
    #         perbaikan val TIDAK monoton: melambat di epoch 2-3 lalu MENGENCANG di
    #         epoch 5-7. Berhenti di epoch 2 mendarat tepat sebelum fase paling produktif.
    #       - Tidak ada jejak overfitting: val 57,6 justru LEBIH RENDAH dari latih 78,4.
    #
    #     Penjelasan tandingan yang belum tersingkir: prosa berangkat dari 103,9 dan
    #     subtitle dari 44,2, jadi penurunan relatif yang lebih besar bisa saja cuma
    #     "buah rendah" milik titik awal yang lebih buruk. Hanya bisa dibedakan dengan
    #     menjalankannya.
    #
    #     Siklus = satu jadwal cosine UTUH dengan warm restart (optimizer direset), dan
    #     BERHENTI SENDIRI ketika satu siklus penuh gagal memberi 2%. Jadi biayanya
    #     maksimal ~12,4 jam dan bisa jauh lebih cepat kalau memang sudah jenuh.
    #     Melanjutkan dari checkpoint yang ada -- 6,3 jam pertama tidak dibuang.
    #
    #     BATAS KLAIM: ini menjawab "bisakah korpus prosa didorong lebih jauh", BUKAN
    #     "apakah prosa mengalahkan subtitle". Untuk yang kedua, subtitle harus diberi
    #     perlakuan siklus yang sama.
    # --- LIGHT NOVEL SAJA: menguji apakah campuran kemarin diencerkan teks ekspositoris ---
    #     Korpus prosa campuran (wiki 36% + berita 36% + LN 28%) KALAH dari subtitle:
    #     kata karangan 13,7% lawan 8,8%, kalah di kelima kategori prompt. Yang paling
    #     mencurigakan: kalahnya PALING TELAK di prompt ekspositoris (17,6% lawan 6,7%) --
    #     justru wilayahnya sendiri.
    #
    #     Dugaan: penyebabnya kosakata Wikipedia yang sangat luas (nama tempat, nama orang,
    #     istilah teknis) -- terlalu banyak kesempatan menghasilkan kata nyaris-benar lalu
    #     meleset. Light novel kosakatanya sempit dan berulang, jadi kalau dugaan ini benar,
    #     angka kata karangan harus TURUN.
    #
    #     BATAS PENAFSIRAN, harus disepakati sebelum hasil dilihat: korpus ini cuma 90,9 MB
    #     = 8,7-9,7 token/param, lawan sub_data200 22,1 dan prosa200 19,8. Jadi:
    #       - kalau MENANG meski data 2,4x lebih sedikit -> bukti kuat isi korpus penting
    #       - kalau KALAH -> ambigu, tak bisa dipisahkan dari "datanya memang kurang"
    #     Pembelaan yang sah: 2 epoch di 9,2 tok/param = paparan ~18,4, praktis di titik
    #     Chinchilla. Yang lebih sedikit adalah KERAGAMAN, bukan paparan.
    #
    #     siklus=1, BUKAN 3 seperti prosa200: siklus tambahan sudah terbukti tidak menolong
    #     (57,6 -> 58,8, memburuk). Tidak ada alasan membayar ulang pelajaran yang sudah dibeli.
    # --- REBALANCE DISTRIBUSI PARAMETER: pindahkan kapasitas dari kosakata ke transformer ---
    #     Temuan 11 Sep: di konfigurasi sekarang (vocab 8000, d_model 256), porsi parameter
    #     model TIMPANG berat --
    #         embedding kosakata (8000x256 + bias) : 2.056.000  = 71,4%
    #         blok transformer                     :   789.000  = 27,4%
    #         embedding posisi                     :    32.768  =  1,1%
    #     Yaitu 71% kapasitas ada di bagian yang MENGHAFAL, cuma 27% di bagian yang
    #     MENGGENERALISASI. Dokumen RENCANA_PERBAIKAN.md mencatat ketimpangan ini untuk
    #     konfigurasi LAMA (d_model 64) dan rebalance-nya dikerjakan, tapi tidak pernah
    #     ditinjau ulang sesudah d_model naik ke 256.
    #
    #     Vocab 4000 membebaskan ~1,03 juta parameter, dipakai memperbesar d_model 256->344:
    #         embedding kosakata (4000x344 + bias) : 1.380.000  = 48,5%
    #         blok transformer                     : 1.420.000  = 49,9%
    #         TOTAL 2.847.160 lawan 2.878.016 (-1,1%) -- praktis setara
    #     Porsi transformer NAIK dari 27% ke 50%: hampir dua kali lipat kapasitas yang
    #     menggeneralisasi, dengan total parameter yang sama.
    #
    #     PERPLEXITY TIDAK SEBANDING dengan run mana pun. Vocab berbeda mengubah jumlah
    #     KELAS (4.000 lawan 8.000, tugas per token lebih mudah) DAN jumlah TOKEN per teks
    #     (vocab kecil memampatkan lebih buruk: 3,83 byte/token lawan 3,71). Dua-duanya
    #     menggeser perplexity tanpa ada hubungannya dengan mutu model.
    #     Perbandingan WAJIB memakai BIT PER BYTE (lihat ukur_bpb.exe), plus kata karangan.
    #
    #     Pembanding: ln_saja (vocab 8000, d256) = 30,9 ppl, 7,6% kata karangan.
    #     Vocab dilatih di corpus_id.txt, SUMBER YANG SAMA dengan vocab_wiki.bpe, jadi yang
    #     berbeda cuma ukurannya.
    #
    #     PRASYARAT: butuh train_gpu.exe hasil build 11 Sep (VOCAB_PATH jadi argumen ke-19).
    #     Netralitas build sudah diverifikasi: 4 run, 2 binary, 2 urutan -> loss cocok
    #     dalam 0,03%, yaitu di dalam derau atomicAdd yang memang selalu ada.
    "ln_vocab4k":  dict(dm=344, dff=1376, nl=1, train="data/train_ln.txt", epoch=2,
                        val="data/val_ln.txt", siklus=1, ambang=0.02,
                        vocab="data/vocab_4000.bpe",
                        catatan="REBALANCE: vocab 8000->4000, d_model 256->344. Transformer "
                                "27%->50% kapasitas. Nilai pakai BIT PER BYTE, bukan ppl"),
    # --- SEQ_LEN 48: menguji apakah 93 token sisanya memang terbuang ---
    #     Diagnostik `diag_loss_posisi.exe` (11 Sep) mengukur loss per POSISI di dalam
    #     jendela 128 token, di kedua checkpoint LN:
    #
    #         posisi 0 (tanpa konteks) : ppl 134,1
    #         loss terbaik             : ppl 20,0 di posisi 35
    #         JENUH di posisi ~35 dari seq_len 128
    #
    #     Jadi attention BEKERJA -- perbaikan 38,9% dari konteks, perplexity jatuh 134 -> 20.
    #     Tapi jangkauan efektifnya cuma ~35 token. Posisi 64-127 bahkan sedikit LEBIH BURUK
    #     daripada 32-63, di KEDUA model (2 epoch dan 6 epoch) -- pola pengenceran attention,
    #     bukan derau.
    #
    #     Tiga epoch tambahan TIDAK memperpanjang jangkauan itu sedikit pun, jadi batas ~35
    #     token adalah sifat model, bukan kurang latihan.
    #
    #     Attention O(n^2): melatih di 128 berarti menghitung matriks 128x128 tiap head tiap
    #     langkah, padahal 73% jendelanya tidak pernah dimanfaatkan.
    #
    #     seq_len 48, BUKAN 32: titik jenuh terukur di 35, jadi 48 memberi kelonggaran di
    #     atasnya. Memotong ke 32 akan memotong jangkauan yang MASIH dipakai model, dan
    #     hasil buruk jadi tidak bisa dibedakan dari "potongannya kekecilan".
    #
    #     Pembanding: ln_saja (seq 128, 2 epoch) = ppl 30,9, kata karangan 7,6%.
    #     CATATAN: emb_posisi menyusut 128x256 -> 48x256, jadi model 20.480 parameter lebih
    #     kecil (0,7% dari 2,88 juta) -- bukan perbandingan yang persis setara parameter.
    "ln_seq48":   dict(dm=256, dff=1024, nl=1, train="data/train_ln.txt", epoch=2, seq=48,
                       val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="seq_len 48 lawan 128. Uji apakah 93 token sisanya terbuang. "
                               "Lawan ln_saja (30,9 / 7,6%)"),
    # --- SUBTITLE SETARA-TOKEN: menutup celah ukuran korpus ---
    #     Perbandingan isi selama ini timpang: subtitle 200 MB lawan LN 90,9 MB. Hasil "seri"
    #     di kata karangan (subtitle 8,5% lawan LN 6,6-7,6%) karena itu selalu bisa dibantah
    #     dua arah -- LN dibebani data 2,4x lebih sedikit, atau justru diuntungkan kosakata
    #     sempit. Run ini menyamakan ukurannya.
    #
    #     Disamakan TOKEN, bukan byte: kompresi BPE berbeda (LN ~3,53 byte/token, subtitle
    #     3,303 terukur dari cache). Menyamakan byte akan memberi subtitle 7% token lebih
    #     banyak. Target 25.722.156 token = angka yang BENAR-BENAR dilaporkan train_gpu untuk
    #     train_ln.txt (lihat log_ln_saja.txt), bukan taksiran.
    #
    #     2 epoch, bukan 6: sudah terbukti 6 epoch cuma memberi -1,3% (ln_saja 30,9 ->
    #     ln_saja6 30,5), di bawah ambang saturasi 2%. Tidak ada alasan membayar 3x lipat.
    #
    #     Validasi SENGAJA tetap val_sederhana.txt yang tak pernah disentuh sejak awal, jadi
    #     run ini sekaligus mengisi tangga d256 yang sudah ada:
    #         20 MB -> 34,1 | 81 MB -> ? | 200 MB -> 31,4 | 659,7 MB -> 31,3
    #
    #     PENILAIANNYA: perplexity hanya sah dibanding tangga subtitle di atas. Untuk
    #     membandingkan dengan LN, WAJIB pakai kata karangan -- berkas validasinya berbeda.
    # DIBATALKAN 12 Sep 2026 (keputusan user), TIDAK PERNAH DIJALANKAN. Entri dibiarkan
    # supaya jelas bahwa run ini pernah disiapkan dan kenapa akhirnya tidak dipakai.
    #   Tujuan asli: menyingkirkan confound "LN cuma menang karena korpusnya lebih besar"
    #   dengan menyamakan JUMLAH TOKEN, bukan megabyte.
    #   Kenapa tidak lagi bernilai: pertanyaan yang mau dijawabnya sudah terjawab dari arah
    #   lain. LN lawan subtitle sudah terukur SERI (1,2 sigma), dan sesudah dugaan ke-10
    #   (distribusi parameter) ikut tersingkir, penghambatnya sudah jelas JUMLAH PARAMETER
    #   (~2,87 juta), bukan korpusnya. Menyamakan token antar dua korpus yang sama-sama
    #   sudah mentok tidak akan menggerakkan apa pun -- cuma ~2,5 jam GPU.
    #   Korpusnya masih ada (data/train_sub_setara.txt, 81 MB) kalau nanti diperlukan.
    "sub_setara": dict(dm=256, dff=1024, nl=1, train="data/train_sub_setara.txt", epoch=2,
                       val="data/val_sederhana.txt", siklus=1, ambang=0.02,
                       catatan="DIBATALKAN, tidak pernah dijalankan -- lihat komentar di atas"),
    # --- LN, 6 EPOCH SATU COSINE: menguji jadwal, bukan korpus ---
    #     Pertanyaan (dari user): 4 epoch di `prosa200` dijalankan sebagai 2 siklus x 2 epoch,
    #     yaitu cosine DI-RESTART di tengah dan optimizer di-reset. Itu bukan hal yang sama
    #     dengan satu jadwal cosine utuh. Hasilnya memburuk (57,6 -> 58,8), dan itu memang
    #     ciri warm restart yang menendang model keluar dari minimumnya -- BUKAN bukti bahwa
    #     epoch tambahan tidak menolong.
    #
    #     Diuji di korpus LN, bukan prosa, karena LN kandidat terkuat yang tersisa:
    #       - kata karangan 6,6% lawan prosa 14,1% (3,9 sigma) dan subtitle 8,5% (1,2 sigma,
    #         yaitu SERI dengan subtitle -- bukan menang)
    #       - paritas itu dicapai dengan token 2,4x LEBIH SEDIKIT (8,94 tok/param lawan 22,1)
    #       - berhenti saat masih menanjak curam: 48,7 -> 30,9 (-37%) di epoch terakhirnya
    #       - tidak ada tanda overfitting: val 30,9 LEBIH RENDAH dari latih 37,8
    #
    #     6 epoch, bukan 4: tiap run harus DARI NOL (cosine tidak bisa disambung dengan
    #     panjang berbeda), jadi menaikkan sekali lebih murah daripada menaiki tangga 4 lalu 8.
    #
    #     KENAPA BUKAN AUTO-STOP: `AMBANG_SATURASI` bekerja di batas SIKLUS, dan tiap siklus
    #     berarti restart -- yaitu justru hal yang sedang dicurigai merusak. Ia juga rusak saat
    #     resume (val_siklus_lalu tidak terbawa), padahal run ini terbukti sering disambung.
    #     Gantinya: baca KURVA validasi per epoch dari log -- jawabannya sama, tanpa restart.
    # --- DUA TEKS di kedalaman 2, jadwal BERSIH: vonis ulang untuk dugaan ke-5 ---
    #     Vonis "dua teks -> acak" MEMBENTUK seluruh rancangan produksi Alice (bank
    #     MEMILIH kandidat, bukan mengarang). Tapi vonis itu sebagian CACAT: `kuat_L2`
    #     mencapai kedalaman lewat growing -- mekanisme yang sama yang terbukti membuat
    #     vonis kedalaman salah (lihat HASIL_EKSPERIMEN.md 2c). Growing me-restart cosine
    #     (terbukti merugikan), menambah parameter, dan melatih blok kedua jauh lebih
    #     sedikit langkah. Ketiganya menghukum kedalaman.
    #
    #     Sekarang train_gpu bisa mulai LANGSUNG di kedalaman 2 dalam satu cosine utuh.
    #
    #     PATOKAN SUDAH ADA, dan itu syarat yang sengaja dipenuhi lebih dulu (langkah [3]
    #     dari urutan kerja yang disepakati): korpus `kuat` dirancang punya langit-langit
    #     patokan non-model 100%, acak 50%. Jadi hasilnya bisa ditafsirkan apa pun angkanya
    #     -- tidak seperti `yatidak` yang patokannya cuma 56% sehingga "model tak mampu"
    #     tidak bisa dibedakan dari "memang tak banyak yang bisa dipelajari".
    #
    #     d216 x 2 lapis = 2.885.552 parameter lawan `kuat` d256 x 1 lapis = 2.876.736
    #     (+0,3%, di dalam derau). Vocab SENGAJA tetap vocab_wiki walau terbukti buruk --
    #     mengubahnya berarti mengubah dua hal sekaligus, kesalahan yang sudah dibuat
    #     sekali hari ini di run `cerita`.
    #
    #     INI GERBANG UNTUK SEMANTIC HEAD. Contrastive learning pada pasangan kalimat
    #     ADALAH tugas dua-teks ini. Kalau tetap ~49%, cabang itu tidak layak dibangun.
    "kuat_L2_bersih": dict(dm=216, dff=864, nl=2, mulai_dalam=2, train="data/train_kuat.txt",
                       epoch=2, val="data/val_kuat.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="DUA TEKS di kedalaman 2, satu cosine, TANPA growing. "
                               "Lawan kuat 49% (patokan non-model 100%, acak 50%). ~1 jam"),
    # --- CERITA UTUH: hipotesis TinyStories, akhirnya diuji dengan bahan yang benar ---
    #     Sepuluh dugaan tersingkir tanpa satu pun menyentuh MAKNA. Uji ukuran dunia
    #     (dunia_satu lawan dunia_banyak) juga SERI. Dari empat properti TinyStories,
    #     percobaan-percobaan itu cuma menirukan satu (dunia kecil). Yang paling mungkin
    #     menentukan justru yang tidak pernah tertiru: CERITA YANG SELESAI DI DALAM
    #     JENDELA MODEL.
    #
    #     Korpus: TinyStories diterjemahkan ke Indonesia (data_prep/buat_korpus_cerita.py),
    #     50.000 cerita, tiap cerita utuh awal-tengah-akhir, rata-rata 155 kata.
    #
    #     TOKENIZER BARU WAJIB, BUKAN PILIHAN. vocab_wiki.bpe (dilatih di 5 MB Wikipedia,
    #     dipakai SETIAP run proyek ini) merusak morfologi Indonesia dan memampatkan buruk.
    #     Diukur di teks yang SAMA PERSIS (cek_morfologi.exe, 14 Sep 2026):
    #
    #       vocab_wiki   : 4.000.000 byte -> 1.024.325 token = 3,91 byte/token
    #       vocab_cerita : 4.000.000 byte ->   556.371 token = 7,19 byte/token  (+84%)
    #
    #       melihat  : mel|ih|at (3)  ->  melihat (1)
    #       matanya  : mat|any|a (3)  ->  matanya (1)
    #       makanan  : m|akan|an (3)  ->  makan|an (2)   <- batas morfem BENAR
    #
    #     Akibatnya menentukan hipotesisnya, bukan sekadar efisiensi:
    #       jendela 128 token, vocab lama : ~500 byte  = ~70 kata  -> SEPARUH cerita
    #       jendela 128 token, vocab baru : ~920 byte  = ~130 kata -> hampir SATU cerita
    #     Dengan vocab lama model TIDAK AKAN PERNAH melihat satu cerita utuh -- yaitu
    #     mengulangi cacat yang sama dengan bahan yang benar.
    #
    #     EPOCH 6, BUKAN 2. Kompresi lebih baik berarti token LEBIH SEDIKIT untuk teks
    #     yang sama (~6,4 juta, bukan 13 juta), jadi lebih sedikit langkah optimizer --
    #     dan jumlah langkah sudah terbukti penting (batching K=8 dulu bikin ppl 1007
    #     lawan 147 justru karena memotong langkah). 6 epoch memberi ~300.000 chunk,
    #     setara total langkah ln_L2.
    #
    #     d116 x 2 lapis: IDENTIK dengan ln_L2, jadi arsitektur bukan variabel.
    #     Perplexity TIDAK sebanding ke run mana pun (vocab berbeda) -- pakai ukur_bpb.exe.
    "cerita":     dict(dm=116, dff=464, nl=2, mulai_dalam=2, train="data/train_cerita.txt",
                       epoch=6, val="data/val_cerita.txt", siklus=1, ambang=0.02,
                       vocab="data/vocab_cerita.bpe",
                       catatan="CERITA UTUH + tokenizer yang benar. Uji TinyStories "
                               "sesungguhnya. Nilai lewat TEKS, ukur dengan bpb. ~3-4 jam"),
    # Kontrol: korpus cerita yang SAMA, tapi tokenizer LAMA. Memisahkan sumbangan
    # TOKENIZER dari sumbangan KORPUS. Tanpa ini, kalau `cerita` berhasil kita tidak tahu
    # mana yang menolong. Lebih mahal (~2x chunk karena kompresi lebih buruk), jadi
    # dijalankan HANYA kalau `cerita` menunjukkan sesuatu -- tidak ada gunanya memisahkan
    # sumbangan dari hasil yang nol.
    "cerita_vlama": dict(dm=116, dff=464, nl=2, mulai_dalam=2, train="data/train_cerita.txt",
                       epoch=6, val="data/val_cerita.txt", siklus=1, ambang=0.02,
                       catatan="KONTROL: korpus cerita + vocab_wiki lama. Memisahkan "
                               "sumbangan tokenizer dari korpus. ~6-8 jam"),
    # --- UKURAN DUNIA: satu seri lawan 270 seri, TOKEN DISAMAKAN ---
    #     Pertanyaan user (13 Sep 2026): "apa yang kurang adalah pemaknaan di tiap katanya".
    #     Sepuluh dugaan sudah tersingkir dan tidak satu pun menyentuh makna. Yang tersisa
    #     datang dari TinyStories (arXiv:2305.07759): model DI BAWAH 10 JUTA parameter bisa
    #     koheren -- ASAL dunianya kecil dan konsisten. Model kita SUDAH di kelas ukuran itu.
    #
    #     Hipotesis itu sebenarnya sudah dicatat di data_prep/buat_korpus_sederhana.py
    #     berbulan-bulan lalu, TAPI diuji dengan OpenSubtitles -- yang menangkap "kalimat
    #     pendek" dan BUKAN "dunia kecil" (ribuan film, ribuan dunia tak berhubungan).
    #     Korpus LN malah memperburuk sumbu itu: 297 volume, ratusan tokoh, nama fantasi.
    #     Jadi hipotesis TinyStories BELUM PERNAH benar-benar diuji di proyek ini.
    #
    #     Uji bersihnya: SATU dunia lawan BANYAK dunia, jumlah token DISAMAKAN.
    #       train_dal.txt   : Date A Live saja, 27 volume  -> 6.836.806 byte
    #       train_multi.txt : cuplikan 270 volume lain     -> 6.787.933 byte  (selisih 0,7%)
    #     Arsitektur, vocab, epoch, jadwal: identik. Yang berbeda CUMA jumlah dunia.
    #
    #     KENAPA d116 2 LAPIS. Sama persis dengan ln_L2, jadi ada titik pembanding ketiga
    #     yang sudah ada (arsitektur sama, 25,7 juta token, 297 dunia). Ukuran lebih kecil
    #     (d64) akan menaikkan token/parameter tapi berisiko merusak pembentukan kata --
    #     d40 terbukti 20% kata karangan, dan kalau katanya sendiri rusak, "apakah teksnya
    #     bermakna" tidak bisa dibaca sama sekali.
    #
    #     RISIKO YANG HARUS DIPERIKSA, BUKAN DIABAIKAN: 1,84 juta token di 1,28 juta
    #     parameter = 1,4 token/parameter (Chinchilla 20). Model akan MENGHAFAL. Arm
    #     satu-dunia akan menghafal lebih efektif karena isinya kurang beragam -- dan
    #     hafalan TERLIHAT seperti koherensi. Karena itu penilaian WAJIB memuat pemeriksaan
    #     penyalinan verbatim (n-gram panjang keluaran dicocokkan ke korpus latih), bukan
    #     cuma dibaca. Tanpa itu hasilnya tidak bisa ditafsirkan.
    #
    #     Perplexity kedua arm TIDAK sebanding (berkas validasi berbeda). Yang dinilai:
    #     teks yang dihasilkan -- kata karangan, pengulangan, penyalinan, dan dibaca.
    "dunia_satu":  dict(dm=116, dff=464, nl=2, mulai_dalam=2, train="data/train_dal.txt",
                        epoch=6, val="data/val_dal.txt", siklus=1, ambang=0.02,
                        catatan="SATU dunia (Date A Live, 27 vol). Lawan dunia_banyak, "
                                "token disamakan. Nilai lewat TEKS, bukan ppl"),
    "dunia_banyak": dict(dm=116, dff=464, nl=2, mulai_dalam=2, train="data/train_multi.txt",
                        epoch=6, val="data/val_multi.txt", siklus=1, ambang=0.02,
                        catatan="270 dunia, token DISAMAKAN dengan dunia_satu. Pembanding "
                                "langsung untuk hipotesis TinyStories"),
    # --- KEDALAMAN pada PARAMETER YANG SAMA: lebar ditukar kedalaman ---
    #     Usul 12 Sep 2026, sesudah uji prompt menunjukkan pembentukan kata JENUH di
    #     ~1,3 juta parameter: ln_d132 (10,0% kata karangan) praktis sama dengan ln_saja
    #     (9,8%) walau 2,2x lebih kecil, sementara ln_d40 (20,0%) hancur. Yang kurang
    #     bukan kosakata, dan bukan korpus (matriks bpb: subtitle 659,7 MB dan LN 90,9 MB
    #     berhenti di langit-langit yang SAMA, 1,4000 lawan 1,4018). Yang tersisa: BENTUK.
    #
    #     KENAPA DUGAAN KE-6 BELUM PERNAH DIUJI BERSIH. Setiap uji kedalaman di proyek ini
    #     (sub20_L4, relevansi_L2, kuat_L2, sub_sat) mencapai kedalaman lewat growing --
    #     terbaca langsung di lognya: "Ronde 1: 1 block -> Ronde 2: 2 block". Itu membawa
    #     restart cosine (terbukti merugikan), penambahan parameter, dan blok kedua yang
    #     dilatih jauh lebih sedikit langkah. Ketiganya menghukum kedalaman.
    #
    #     Sekarang train_gpu menerima KEDALAMAN AWAL (argumen ke-20), jadi model bisa
    #     dimulai langsung di 2 atau 4 lapis dalam SATU cosine utuh.
    #
    #     Dipatok di ~1,29 juta parameter, bukan 2,88 juta, supaya perubahan apa pun bisa
    #     ditimpakan ke KOMPOSISI dan bukan kosakata -- dan supaya murah.
    #       L=1 d=132 -> 1.290.776   (sudah ada: ln_d132, bpb 1,4781, karangan 10,0%)
    #       L=2 d=116 -> 1.274.952   (-1,2%)
    #       L=4 d=100 -> 1.302.600   (+0,9%)
    #     Selisih parameter antar ketiganya di dalam derau. Korpus, vocab, validasi,
    #     epoch, jadwal: identik dengan ln_d132. Yang berubah CUMA lebar lawan kedalaman.
    #
    #     HARAPAN JUJUR: ini tidak akan membuat model menulis prosa bermakna. Kalau
    #     kedalaman memang mengikat, tandanya lompatan bpb jauh di atas lantai derau
    #     (~1%). Kalau tidak ada yang bergerak, dugaan ke-6 akhirnya tersingkir bersih.
    "ln_L2":      dict(dm=116, dff=464, nl=2, mulai_dalam=2, train="data/train_ln.txt",
                       epoch=2, val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="KEDALAMAN 2 pada ~1,27 jt param (lawan ln_d132 1 lapis, "
                               "1,29 jt, bpb 1,4781). Satu cosine, TANPA growing"),
    "ln_L4":      dict(dm=100, dff=400, nl=4, mulai_dalam=4, train="data/train_ln.txt",
                       epoch=2, val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="KEDALAMAN 4 pada ~1,30 jt param. Satu cosine, TANPA growing"),
    # --- KURVA KAPASITAS di korpus LN: d40 / d132 lawan d256 yang sudah ada ---
    #     Usul user (12 Sep 2026). Bentuk aslinya: "korpus LN sekarang ~8,9 token/parameter;
    #     bagaimana kalau parameternya diperkecil sampai 20 tok/param, lalu 70 tok/param?"
    #
    #     LURUSKAN DULU apa yang diuji. Rasio 20 token/parameter ala Chinchilla itu aturan
    #     MEMBAGI ANGGARAN KOMPUTASI saat ukuran model DAN jumlah data sama-sama bebas dipilih.
    #     Di sini datasetnya TETAP (25,7 juta token), jadi mengecilkan model cuma membuang
    #     kapasitas tanpa imbalan. Ramalannya: hasil memburuk MONOTON, tidak ada titik optimal
    #     yang muncul di tengah. Itu BUKAN alasan untuk tidak menjalankannya.
    #
    #     DUA HAL yang cuma bisa didapat dari sini:
    #
    #     1. UJI YANG BISA MEMBANTAH KESIMPULAN SEKARANG. Dokumentasi menyatakan "yang mengikat
    #        adalah jumlah parameter (~2,87 juta)". Kalau itu benar, memotong parameter jadi
    #        SEPERDELAPAN (d40) harus menyakitkan banyak. Kalau d40 ternyata cuma sedikit lebih
    #        buruk dari d256, kesimpulan itu SALAH dan yang mengikat sebenarnya BENTUK
    #        arsitekturnya (1 blok, konteks 128), bukan jumlah parameternya.
    #
    #     2. EKSPONEN PENSKALAAN BERHENTI JADI ASUMSI. Sekarang seluruh ramalan kapasitas
    #        berdiri di atas DUA titik (d256/d512, korpus subtitle) ditambah eksponen 0,34 yang
    #        DIPINJAM dari Chinchilla, bukan diukur di sini. d40 + d132 + d256 memberi TIGA
    #        titik di korpus yang sama, cukup untuk mencocokkan kurvanya sendiri.
    #
    #     Ukuran dipilih supaya rasionya jatuh tepat di angka yang diminta:
    #       d132 -> 1.290.776 parameter -> 19,9 tok/param  (Chinchilla)
    #       d40  ->   352.560 parameter -> 73,0 tok/param  (setara sub_penuh yang 72,6)
    #
    #     Efek samping yang ikut terukur: porsi blok transformer jatuh 27,3% -> 16,2% -> 5,4%.
    #     Di d40 modelnya praktis tinggal tabel pencarian. Itu menguji keseimbangan
    #     vocab/transformer dari ujung YANG BERLAWANAN dengan ln_vocab4k.
    #
    #     SEMUA DIPATOK SAMA seperti ln_saja supaya cuma d_model yang berubah: korpus
    #     train_ln.txt, vocab 8000 (bawaan, TANPA argumen vocab), 2 epoch, satu cosine,
    #     val_ln.txt. Dinilai dengan ukur_bpb.exe lawan patokan ln_saja 1,4018 bpb --
    #     BUKAN perplexity, walau di sini vocab-nya kebetulan sama.
    "ln_d132":    dict(dm=132, dff=528, nl=1, train="data/train_ln.txt", epoch=2,
                       val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="KURVA KAPASITAS 2/3: 1,29 jt param = 19,9 tok/param "
                               "(titik Chinchilla). Lawan ln_saja 1,4018 bpb. ~2,5-3,5 jam"),
    "ln_d40":     dict(dm=40, dff=160, nl=1, train="data/train_ln.txt", epoch=2,
                       val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="KURVA KAPASITAS 3/3: 352 rb param = 73,0 tok/param "
                               "(setara sub_penuh). Blok transformer cuma 5,4%. ~1,5-2,5 jam"),
    "ln_saja6":   dict(dm=256, dff=1024, nl=1, train="data/train_ln.txt", epoch=6,
                       val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="LN 6 epoch SATU cosine. Lawan ln_saja (2 epoch, ppl 30,9). "
                               "Baca kurva per-epoch untuk titik jenuhnya. ~13 jam"),
    "ln_saja":    dict(dm=256, dff=1024, nl=1, train="data/train_ln.txt", epoch=2,
                       val="data/val_ln.txt", siklus=1, ambang=0.02,
                       catatan="LIGHT NOVEL saja 90,9 MB. Dinilai lewat KATA KARANGAN "
                               "(prosa 13,7% / subtitle 8,8%), bukan perplexity. ~4 jam"),
    "prosa200":   dict(dm=256, dff=1024, nl=1, train="data/train_prosa200.txt", epoch=2,
                       val="data/val_prosa.txt", siklus=3, ambang=0.02,
                       catatan="ISI korpus: prosa lawan subtitle, 3 siklus cosine dgn "
                               "auto-stop 2%. Dinilai lewat teks, BUKAN perplexity"),
    # --- TAHAP 2a: mengajari STRUKTUR MENJAWAB, bukan menambah kefasihan ---
    #     sub_data200 membuktikan data menurunkan perplexity (34,1 -> 31,4) tapi kemampuan
    #     menjawab TIDAK berubah sama sekali: "Siapa nama kamu?" tetap dibalas kalimat
    #     subtitle acak. Sebabnya model tidak pernah melihat pasangan tanya->jawab sebagai
    #     satu unit dengan batas giliran yang ditandai.
    #
    #     Korpus dialog: 400rb pasangan bertanda ">>" (tanya) dan "<<" (jawab), diekstrak
    #     dari train_200mb.txt -- penanda terverifikasi NOL kali di seluruh 659,7 MB korpus
    #     DAN di val_sederhana.txt, jadi tidak mungkin tertukar dengan teks biasa.
    #
    #     BERANGKAT dari bobot model_sub_data200.bin (disalin ke model_dialog_terakhir.bin),
    #     BUKAN dari nol -- ini penyetelan di atas pretraining, bukan pretraining baru.
    #     lr 1e-4 (10x lebih kecil dari pretraining) supaya yang sudah dipelajari tidak
    #     tergeser habis.
    "dialog2a":   dict(dm=256, dff=1024, nl=1, train="data/train_dialog.txt", epoch=3,
                       val="data/val_dialog.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="TAHAP 2a: struktur menjawab, 400rb pasangan. ~3 jam"),
    # --- TAHAP 2b: JAWABAN YANG RELEVAN, di atas struktur yang sudah dikuasai 2a ---
    #     2a mengajari model menghasilkan tepat satu giliran lalu berhenti (berhasil), tapi
    #     isinya tetap tidak menjawab -- wajar, karena dialog film sendiri sering tidak
    #     menjawab ("Archer, apa kau baik-baik saja?" -> "Siapa disana?").
    #
    #     Data Alice berbeda: 1.191 pasangan yang jawabannya BENAR-BENAR menanggapi, 97%
    #     berformat "[emosi] balasan". Tag emosi SENGAJA dipertahankan -- itu format keluaran
    #     Alice yang sebenarnya, dan sekaligus ukuran tajam: tag yang sah = model belajar.
    #
    #     RISIKO YANG DISADARI: 1.191 contoh diulang 15x, 2 epoch = ~30 kali lewat per
    #     contoh. Itu wilayah hafalan. 63% data subtitle dicampur untuk meredamnya, dan
    #     hasilnya HARUS diperiksa terhadap hafalan (bandingkan keluaran dengan isi korpus),
    #     bukan dinilai dari perplexity saja.
    #
    #     lr 5e-5 -- setengah dari 2a, karena pengulangan tinggi memperbesar risiko hafalan.
    "alice2b":    dict(dm=256, dff=1024, nl=1, train="data/train_alice.txt", epoch=2,
                       val="data/val_alice.txt", siklus=1, ambang=0.02, lr=5e-5,
                       catatan="TAHAP 2b: kepribadian Alice, 1.191 pasangan x15 + subtitle. ~25 menit"),
    # --- UJI PEMISAH: batas KAPASITAS atau batas DATA? ---
    #     2a & 2b menunjukkan model belajar BENTUK dengan andal (struktur giliran, register,
    #     83% tag emosi sah, 0% hafalan) tapi tidak belajar MAKNA. Dua penjelasan belum
    #     terpisah: (a) 2,9 juta parameter memang terlalu kecil, atau (b) model belum pernah
    #     diberi cukup data yang benar-benar relevan.
    #
    #     Korpus sintetis ini menyingkirkan (b) sepenuhnya: relevansi sepele, konsisten 100%,
    #     200.000 contoh. Dua tugas yang bisa diperiksa mesin -- SALIN (jawaban wajib memuat
    #     kata dari pertanyaan) dan PILIH (wajib memilih yang pertama dari dua).
    #
    #     Kata validasi TIDAK PERNAH dilatih, jadi menghafal tidak bisa lulus.
    #
    #     GAGAL di sini = vonis kapasitas, dan korpus penuh 659,7 MB tidak perlu dijalankan.
    #     LULUS di sini = kapasitas cukup, yang kurang datanya -- perbanyak data yang menjawab.
    #
    #     Berangkat dari model_dialog2a.bin (struktur giliran sudah dikuasai, dan belum
    #     overfit seperti alice2b).
    "relevansi":  dict(dm=256, dff=1024, nl=1, train="data/train_relevansi.txt", epoch=2,
                       val="data/val_relevansi.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI kapasitas vs data: salin+pilih, kata uji ditahan. ~1 jam"),
    # --- UJI YANG SAMA, DI KEDALAMAN 2 ---
    #     Hasil kedalaman 1 (2 Sep 2026): SALIN cocok-persis 4%, 3-huruf-awal 36%,
    #     kemiripan 0,48 (acak 0,25), PILIH 71% (acak 50%). Model JELAS memperhatikan
    #     pertanyaan tapi tidak bisa menyalin satu kata pun dengan tepat, bahkan setelah
    #     200.000 contoh sempurna. Epoch ke-2 malah memperburuk validasi (10,1 -> 11,4).
    #
    #     KENAPA KEDALAMAN, BUKAN UKURAN. Penyalinan token yang tepat dari konteks
    #     dijalankan lewat "induction head", dan mekanisme itu menuntut KOMPOSISI DUA
    #     LAPISAN attention -- satu menemukan kemunculan sebelumnya, satu menyalinnya.
    #     Transformer satu lapis secara struktural tidak bisa membentuknya: bukan kurang
    #     latihan, bukan kurang parameter, jalurnya memang tidak ada. Jadi vonis "2,9 juta
    #     parameter terlalu kecil" BELUM SAH sampai kedalaman 2 diuji.
    #
    #     Ini juga menunjukkan peta kedalaman lama (d1 36,1 ... d4 31,4) mengukur hal yang
    #     SALAH untuk pertanyaan ini: perplexity mengukur seberapa baik model mencocokkan
    #     data, bukan ALGORITMA apa yang bisa diwakilinya. Dua model bisa berperplexity
    #     nyaris sama sementara yang satu mampu menyalin dari konteks dan yang satu mustahil.
    #
    #     nl=2 memakai resep growing: ronde 1 melatih kedalaman 1, lalu block ditambah dan
    #     ronde 2 melatih kedalaman 2 -- data, jadwal, dan jumlah langkah IDENTIK. Satu run
    #     memberi kedua titik, jadi perbandingannya bersih. ~2 jam.
    "relevansi_L2": dict(dm=256, dff=1024, nl=2, train="data/train_relevansi.txt", epoch=2,
                         val="data/val_relevansi.txt", siklus=1, ambang=0.02, lr=1e-4,
                         catatan="UJI kedalaman 2 lawan kedalaman 1 (SALIN persis 4%). ~2 jam"),
    # --- UJI RELEVANSI VERSI DIPERBAIKI: kosakata 1.600 -> 40.000 ---
    #     Versi pertama punya cacat yang membatalkan kesimpulannya: 1.600 kata latih di
    #     100.000 contoh = tiap kata muncul ~62 kali. Itu cukup untuk MENGHAFAL 1.600
    #     asosiasi tanpa pernah membentuk operasi menyalin umum -- sehingga gagal di kata
    #     asing memang sudah pasti, dan ujinya tidak bisa membedakan "tak punya mekanisme
    #     menyalin" dari "menghafal 1.600 pasangan".
    #
    #     Versi ini: 32.000 kata latih, tiap kata muncul ~3,1 kali. Menghafal mustahil.
    #     Lulus hanya mungkin lewat operasi menyalin yang benar-benar berlaku umum.
    #
    #     KEDALAMAN 1, karena di situ sinyal menyalin paling kuat (SALIN 3-huruf-awal 36%
    #     lawan 0% di kedalaman 2) -- meski perplexity kedalaman 2 lebih baik (8,6 lawan
    #     10,4). Dua ukuran itu bergerak BERLAWANAN, terbukti dua kali; perplexity tidak
    #     dipakai memilih di sini.
    #
    #     Titik berangkat sama seperti dua uji sebelumnya: model_dialog2a.bin.
    "relevansi2": dict(dm=256, dff=1024, nl=1, train="data/train_relevansi2.txt", epoch=2,
                       val="data/val_relevansi2.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI diperbaiki: 40rb kata, hafalan mustahil. ~1 jam"),
    # --- UJI KEDALAMAN 2, DIULANG DENGAN KORPUS YANG BENAR ---
    #     Kesimpulan "kedalaman 2 tidak menolong" (2 Sep) diukur di korpus versi 1 yang
    #     punya celah hafalan, jadi TIDAK SAH dan harus diulang. Di korpus yang benar,
    #     kedalaman 1 mencapai SALIN persis 12%, 3-huruf 40%, PILIH 92% -- itu pembanding
    #     yang harus dilawan sekarang.
    #
    #     nl=2 memakai resep growing: ronde 1 kedalaman 1, ronde 2 kedalaman 2, data dan
    #     jadwal identik dalam SATU proses. Perbandingan lintas-run sudah dua kali
    #     menyesatkan di sesi ini, jadi kedua titik diambil dari run yang sama.
    #
    #     Diukur dengan nilai_relevansi.py + data/val_relevansi2.txt -- BUKAN val lama,
    #     karena sebagian kata val lama ada di data latih versi baru.
    "relevansi2_L2": dict(dm=256, dff=1024, nl=2, train="data/train_relevansi2.txt", epoch=2,
                          val="data/val_relevansi2.txt", siklus=1, ambang=0.02, lr=1e-4,
                          catatan="UJI kedalaman 2 dgn korpus benar. Lawan SALIN 12%/PILIH 92%. ~3-5 jam"),
    # --- UJI PERUTEAN: fungsi INTI AliceBrain, diukur langsung ---
    #     Peran AliceBrain (ditetapkan 3 Sep 2026): lapisan pertama -- kepribadian yang
    #     bicara, sekaligus penjembatan ke Qwen Math / Qwen Code / model pengetahuan umum
    #     dan kontrol Windows. Alasannya RAM & latensi: gemma2-2B ~1,5-2,6 GB dan menjawab
    #     dalam detik, padahal pengetahuannya tidak dipakai untuk peran ini; AliceBrain
    #     ~11 MB dan milidetik.
    #
    #     Uji relevansi memetakan kemampuan ke peran itu: MEMILIH spesialis = PILIH = 98%
    #     (kuat), MENYAMPAIKAN isi apa adanya = SALIN = 4-8% (lemah). Untungnya router
    #     tidak perlu menyalin -- kode di sekelilingnya sudah memegang teks pengguna.
    #
    #     Tapi PILIH 98% itu diukur di tugas mainan yang KEDUA PILIHANNYA TERTULIS di
    #     pertanyaan. Perutean sungguhan jauh lebih sulit: kategorinya tidak tertulis,
    #     harus disimpulkan dari maksud kalimat bebas. Uji ini mengukur yang sebenarnya.
    #
    #     Template DAN isian validasi tidak pernah dilatih (dipisah 70/30), jadi menghafal
    #     pola tidak bisa lulus -- pelajaran dari uji relevansi versi 1.
    #
    #     nl=2 karena kedalaman 2 terbukti jauh lebih baik di PEMILIHAN (98% lawan 86%),
    #     dan perutean adalah pemilihan. Resep growing memberi kedua kedalaman dalam satu
    #     run, jadi perbandingannya tetap bersih.
    "rute":       dict(dm=256, dff=1024, nl=2, train="data/train_rute.txt", epoch=2,
                       val="data/val_rute.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI PERUTEAN: 5 kategori, template uji ditahan. ~40 menit"),
    # --- ALICEBRAIN GABUNGAN: semua perilaku sekaligus, dalam SATU model ---
    #     Sepanjang sesi ini tiap kemampuan diukur di model BERBEDA, dan tiap pelatihan
    #     MENGHAPUS yang sebelumnya: model_rute lupa kepribadian, model_relevansi2 lupa
    #     cara bicara sama sekali. Alice yang sesungguhnya butuh semuanya bersamaan --
    #     dan itu belum pernah diuji.
    #
    #     Format: "<< [rute][emosi] ucapan" -- tujuan, emosi, ucapan dalam satu keluaran.
    #     Untuk kategori spesialis ucapannya cuma sahutan singkat; jawaban sebenarnya datang
    #     dari Qwen Math/Code/pengetahuan dan disisipkan lewat SLOT yang diisi kode. Model
    #     tidak boleh mengetik ulang isi yang sudah kita punya -- SALIN cuma 4-8%.
    #
    #     INI UJI PENENTUAN UKURAN, BUKAN LULUS-GAGAL. User tidak mengunci 2,9 juta
    #     parameter. Mulai dari situ karena paling cepat; kalau ada perilaku yang runtuh,
    #     YANG RUNTUH DULUAN memberi tahu apa yang harus dibesarkan. Ruangnya lega:
    #     d1024 kedalaman 2 (~33 juta) masih ~132 MB untuk inference, sepuluh kali lebih
    #     ringan dari gemma2-2B.
    #
    #     nl=1: kedalaman 2 di uji perutean terbaca 11% BUKAN karena kapasitas, melainkan
    #     karena readout diinisialisasi ulang saat block ditambah dan 2 epoch tidak cukup
    #     memulihkan formatnya. Menambah kedalaman ditunda sampai dasar kedalaman 1 terukur.
    "alicebrain": dict(dm=256, dff=1024, nl=1, train="data/train_alicebrain.txt", epoch=3,
                       val="data/val_alicebrain.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="GABUNGAN rute+emosi+kepribadian. Uji ukuran. ~1,5 jam"),
    # --- v2: jalur ngobrol diubah dari MENGARANG jadi MEMILIH ---
    #     v1 berhasil di rute/format/emosi (99%) tapi ucapan ngobrol yang DIKARANG tetap
    #     rusak, sementara sahutan spesialis yang DIPILIH dari 8 kalimat tetap sempurna.
    #     Polanya konsisten sepanjang proyek: memilih kuat (92-98%), mengarang lemah (4-8%).
    #     Maka jalur terakhir diubah bentuknya agar memakai kemampuan yang ADA.
    #
    #     Kandidat disodorkan di prompt, model menunjuk nomornya. Di produksi kandidat
    #     datang dari pencarian di bank kalimat Alice -- kepribadiannya dijamin karena
    #     kalimatnya memang tulisan Alice, bukan karangan model. Acak murni = 33%.
    "alicebrain2": dict(dm=256, dff=1024, nl=1, train="data/train_alicebrain2.txt", epoch=3,
                        val="data/val_alicebrain2.txt", siklus=1, ambang=0.02, lr=1e-4,
                        catatan="v2: ngobrol MEMILIH kandidat (acak 33%). ~2 jam"),
    # --- DIAGNOSA: kurang DATA TUGAS, atau tak punya REPRESENTASI MAKNA? ---
    #     v2 mencapai 100% di kategori spesialis tapi jalur ngobrol (memilih balasan cocok
    #     dari 3 kandidat) cuma 40% lawan acak 33%. Dua sebab belum terpisah:
    #       (a) data tugas terlalu sedikit -- ngobrol cuma 760 pasangan unik, sedangkan
    #           perutean yang berhasil punya 100.000 contoh atas 5 kelas
    #       (b) representasi makna di model dasar lemah -- kalau makna memang tidak
    #           terwakili, tidak ada jumlah contoh yang menolong
    #
    #     Korpus ini memakai tugas yang IDENTIK dengan ngobrol, cuma bahannya 387.130
    #     pasangan subtitle (lawan 760). BISA belajar -> penghambatnya jumlah data, dan
    #     menaikkan parameter belum tentu perlu. TETAP ~33% -> representasi maknanya yang
    #     tidak ada, dan barulah menaikkan ukuran model jelas sasarannya.
    #
    #     Posisi jawaban benar DIACAK (terverifikasi 33,4/33,3/33,3) -- uji PILIH terdahulu
    #     yang terbaca 98% ternyata selalu menaruh jawaban di posisi pertama, jadi bisa
    #     dilalui lewat aturan posisi tanpa memahami apa pun.
    "cocok":      dict(dm=256, dff=1024, nl=1, train="data/train_cocok.txt", epoch=2,
                       val="data/val_cocok.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="DIAGNOSA pencocokan makna: 387rb pasangan (acak 33%). ~2 jam"),
    # --- KORPUS PENUH 659,7 MB: memperbaiki REPRESENTASI MAKNA di model dasar ---
    #     Diagnosa 3 Sep 2026 menyingkirkan dugaan "kurang data tugas": pencocokan makna
    #     dengan 387.130 pasangan (500x lipat dari 760 milik Alice) tetap di 35% lawan acak
    #     33%, dengan sebaran jawaban RATA -- model benar-benar menebak, bahkan tidak
    #     memanfaatkan tumpang-tindih kata. Yang tersisa: representasi makna di model dasar.
    #
    #     Itu yang diperbaiki pretraining lebih banyak. 22,1 -> 73,5 token/parameter, dan
    #     datanya sudah ada di disk sejak 1 Sep -- tidak perlu mencari apa pun.
    #
    #     Melanjutkan dari model_sub_data200.bin (yang sudah melihat 200 MB pertama), jadi
    #     ini continued pretraining. Validasi tetap val_sederhana.txt yang TIDAK PERNAH
    #     diubah, supaya hasilnya langsung sebanding dengan 31,4.
    #
    #     ~23 jam per epoch. Titik simpan tiap 20.000 chunk, jadi bisa dihentikan kapan pun
    #     dan checkpoint tengah-epoch bisa diukur tanpa menunggu epoch tuntas.
    "sub_penuh":  dict(dm=256, dff=1024, nl=1, train="data/train_besar.txt", epoch=2,
                       val="data/val_sederhana.txt", siklus=1, ambang=0.02,
                       catatan="KORPUS PENUH 659,7 MB (73,5 tok/param). Lawan 31,4. ~46 jam"),
    # --- LEBAR 256 -> 512: tuas berpindah dari DATA ke KAPASITAS ---
    #     Vonis 5 Sep 2026: data HABIS sebagai tuas. Kurva sebersih buku teks --
    #     20->200 MB memberi -7,9% (34,1 -> 31,4), lalu 200->659,7 MB cuma -0,3%
    #     (31,4 -> 31,3). Menambah 459 MB teks dan 335 juta token diproses membeli
    #     sepersepuluh poin perplexity. Model 2,88 juta parameter JENUH di ~31,3.
    #
    #     KENAPA KEDALAMAN 1, BUKAN 2, meski d512 nl=2 (10,47 jt param) persis di titik
    #     Chinchilla 19,9 tok/param: kedalaman 2 mengubah DUA hal sekaligus (lebar DAN
    #     kedalaman), jadi kalau menang tidak ketahuan mana penyebabnya -- kekeliruan yang
    #     sudah membatalkan kesimpulan sub20 vs sub20_L4 dulu. Kedalaman 1 mengubah SATU
    #     hal, korpus dan validasi identik, langsung sebanding dengan 31,3. Dan waktunya
    #     seperempat.
    #
    #     d512 nl=1 = 7.320.896 parameter, 28,5 token/param -- di atas Chinchilla, wilayah
    #     "model kecil dilatih lama" yang memang cocok untuk perangkat terbatas.
    #     ~42 MB untuk inference (gemma2-2B ~1,5 GB), jadi alasan awal memilih model kecil
    #     tetap utuh.
    #
    #     MULAI DARI NOL -- bobot d256 tidak bisa diwarisi, bentuk matriksnya beda.
    #     1 epoch supaya jadwal cosine tuntas penuh dalam satu lintasan.
    "d512":       dict(dm=512, dff=2048, nl=1, train="data/train_besar.txt", epoch=1,
                       val="data/val_sederhana.txt", siklus=1, ambang=0.02,
                       catatan="LEBAR 256->512 (7,32 jt param, 28,5 tok/param). Lawan 31,3. ~2 hari"),
    # --- UJI KEMAMPUAN di basis d512: apakah pemahaman makna muncul seiring ukuran? ---
    #     d512 menurunkan perplexity 31,3 -> 29,9 (-4,5%), dan membuktikan kapasitas ~15x
    #     lebih efektif daripada data (yang cuma -0,3%). Tapi perplexity BUKAN tujuannya --
    #     sudah 3x terbukti bergerak BERLAWANAN dengan kemampuan yang Alice butuhkan.
    #
    #     Uji `cocok` di d256 GAGAL TOTAL: 33% lawan acak 33%, sebaran jawaban RATA (bukan
    #     aturan posisi), bahkan dengan 387.130 pasangan -- 500x lipat data tugas tidak
    #     menggerakkan apa pun. Itu menyingkirkan "kurang data tugas" sebagai sebab.
    #
    #     Di sini yang diuji: apakah 2,5x parameter menggerakkannya.
    #       BERGERAK NAIK -> pemahaman makna muncul seiring ukuran, jalannya lurus: besarkan
    #       TETAP 33%     -> ada penghalang SELAIN ukuran; tersangka berikutnya seq_len 128
    #                        (konteks mungkin terlalu pendek untuk membentuk representasi makna)
    #
    #     Berangkat dari model_d512.bin. lr 1e-4 seperti fine-tune sebelumnya.
    "cocok512":   dict(dm=512, dff=2048, nl=1, train="data/train_cocok.txt", epoch=2,
                       val="data/val_cocok.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI pencocokan makna di d512. Lawan 33% (acak). ~5 jam"),
    # --- YA/TIDAK: memisahkan "tak bisa membandingkan" dari "tak bisa mengindeks" ---
    #     `cocok` menuntut TIGA hal: membandingkan, menghitung posisi, mengeluarkan angka.
    #     Dua yang terakhir INDIREKSI murni -- memetakan "kandidat ketiga" ke token "3"
    #     tidak ada hubungannya dengan makna. Kegagalan bisa di mana saja dan `cocok` tidak
    #     memisahkannya.
    #
    #     Bentuk ya/tidak membuang keduanya: satu pertanyaan, satu kandidat, jawab ya/tidak.
    #
    #     PATOKAN DIUKUR DULU (aturan baru 7 Sep, setelah patokan hitung-kata ternyata
    #     mengalahkan dua model di `cocok`): acak 50%, hitung-kata-bersama 56%, patokan
    #     palsu panjang-mirip 51%. Jadi target yang harus dikalahkan = 56%.
    #
    #     BISA >56%   -> kemampuan membandingkan ADA, yang menghalangi format indeksnya
    #     TETAP ~50-56% -> membandingkan dua teks memang di luar jangkauan skala ini
    #
    #     d256 dipakai (bukan d512) karena lebih murah DAN karena d512 tidak menunjukkan
    #     keunggulan apa pun di tugas serumpun (28%/32% lawan acak 33%).
    "yatidak":    dict(dm=256, dff=1024, nl=1, train="data/train_yatidak.txt", epoch=2,
                       val="data/val_yatidak.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI membandingkan 2 teks, ya/tidak. Lawan patokan 56%. ~1 jam"),
    # --- UJI PENGENCERAN GRADIEN (tanpa perubahan kode) ---
    #     `yatidak` gagal dengan cara yang sangat khas: model menjawab "ya" 150 dari 150
    #     kali. Itu STRATEGI MALAS, bukan tebakan acak -- dan cuma ketahuan karena sebaran
    #     jawaban ikut dicetak.
    #
    #     Tersangkanya: token jawaban cuma SATU dari ~40 token, jadi 2,5% dari sinyal
    #     gradien. Sisanya habis memprediksi teks pertanyaan dan kandidat yang tidak bisa
    #     dipengaruhi model. Terverifikasi di kode: gpu_cross_entropy_forward menghitung
    #     loss di SELURUH 128 posisi tanpa penutup, dan chunk dipotong dari aliran token
    #     secara sembarang sehingga tidak sejajar batas contoh.
    #
    #     Fine-tuning instruksi di industri MENUTUP loss pada bagian prompt persis untuk
    #     alasan ini. Menerapkannya butuh perubahan kernel + jalur data, jadi hipotesisnya
    #     diuji dulu lewat DATA saja: jawaban diulang 8x sehingga porsinya naik ke ~31%
    #     (~12x tekanan). Nol risiko kode.
    #
    #     MEMBAIK  -> pengenceran gradien memang penghambatnya; penutup loss layak dibangun
    #                 dan akan memperbaiki SEMUA fine-tuning ke depan
    #     TETAP    -> bukan pengenceran; membandingkan dua teks memang di luar jangkauan
    #
    #     Patokan yang harus dikalahkan tetap 56% (hitung kata bersama), acak 50%.
    "yatidak8":   dict(dm=256, dff=1024, nl=1, train="data/train_yatidak8.txt", epoch=2,
                       val="data/val_yatidak8.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI pengenceran gradien: jawaban 8x (2,5%->31%). Lawan 56%. ~1 jam"),
    # --- UJI SINYAL KUAT: batas terakhir "bisa membandingkan dua teks atau tidak" ---
    #     Empat dugaan sudah tersingkir: data tugas (500x), ukuran model (2,5x), panjang
    #     konteks (contoh 39 token lawan jendela 128), pengenceran gradien (12x tekanan --
    #     yatidak8 tetap 51% dengan jawaban "ya" 150/150).
    #
    #     TAPI uji-uji itu punya cacat bersama: LANGIT-LANGITNYA TIPIS. Di `yatidak`,
    #     patokan hitung-kata cuma 56% lawan acak 50% -- imbalan mempelajari aturannya
    #     cuma 6 poin, jadi tidak bisa dibedakan "model tak mampu" dari "memang tak banyak
    #     yang bisa dipelajari".
    #
    #     Korpus ini menutup celah itu: kasus "ya" dibuat berbagi >=3 kata dengan
    #     pertanyaan, kasus "tidak" berbagi NOL kata. PATOKAN TERUKUR 100% -- aturannya
    #     sesederhana mungkin dan hadiahnya sebesar mungkin.
    #
    #     BISA (>90%)  -> mekanisme membandingkan ADA; kegagalan sebelumnya soal sinyal
    #                     terlalu lemah untuk dikejar, bukan ketidakmampuan
    #     TETAP ~50%   -> membandingkan dua teks memang DI LUAR JANGKAUAN kelas model ini,
    #                     dan itu vonis yang benar-benar tertutup
    "kuat":       dict(dm=256, dff=1024, nl=1, train="data/train_kuat.txt", epoch=2,
                       val="data/val_kuat.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="UJI sinyal kuat, patokan 100%. Vonis terakhir. ~1 jam"),
    # --- KEDALAMAN 2 di tugas BERSIH: variabel terakhir yang tersisa ---
    #     `kuat` menutup empat dugaan sekaligus: di tugas berlangit-langit 100% yang bisa
    #     dipecahkan dengan menghitung kata bersama, model kedalaman 1 tetap menjawab "ya"
    #     150/150 (49%). Bukan kurang data, bukan kurang parameter, bukan konteks pendek,
    #     bukan gradien encer, bukan sinyal lemah.
    #
    #     Kesimpulan "kedalaman tidak menolong" (2 Sep) TIDAK SAH -- diukur di korpus
    #     relevansi yang punya celah hafalan. Di tugas bersih kedalaman belum pernah diuji.
    #
    #     ALASAN MEKANISTIS: membandingkan menuntut KOMPOSISI dua lapis -- satu attention
    #     menemukan kecocokan antar-posisi, lapis berikutnya menyimpulkannya jadi keputusan.
    #     Satu lapis bisa memperhatikan ATAU menyimpulkan, tidak keduanya sekaligus. Ini
    #     hipotesis yang sama dengan induction head dulu, tapi ujinya sekarang bersih:
    #     langit-langit 100%, tanpa celah hafalan, tanpa sinyal tipis.
    #
    #     Resep growing memberi KEDUA kedalaman dalam satu proses (ronde 1 = kedalaman 1,
    #     ronde 2 = kedalaman 2), data dan jadwal identik -- perbandingan lintas-run sudah
    #     berkali-kali menyesatkan di sesi ini.
    #
    #     CATATAN: ronde 2 mewarisi masalah readout diinisialisasi ulang saat block ditambah
    #     (itu yang membuat uji rute kedalaman 2 terbaca 11% padahal cuma belum pulih).
    #     Kalau ronde 2 terlihat gagal, periksa dulu apakah formatnya pulih sebelum
    #     menyimpulkan apa pun.
    "kuat_L2":    dict(dm=256, dff=1024, nl=2, train="data/train_kuat.txt", epoch=2,
                       val="data/val_kuat.txt", siklus=1, ambang=0.02, lr=1e-4,
                       catatan="KEDALAMAN 2 di tugas bersih (patokan 100%). Lawan 49%. ~2,5 jam"),
}


def ck(nama):
    return "checkpoints/model_%s.bin" % nama


def logf(nama):
    return "log_%s.txt" % nama


def hidup():
    """True kalau train_gpu.exe sedang jalan (tasklist -- tidak ada pgrep di Windows)."""
    h = subprocess.run(["tasklist", "/FI", "IMAGENAME eq train_gpu.exe", "/NH"],
                       capture_output=True, text=True)
    return "train_gpu.exe" in h.stdout


def baca(p):
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def posisi(nama):
    """(ronde, epoch, ppl_terbaik) dari log -- dipakai memutuskan kapan aman berhenti."""
    isi = baca(logf(nama))
    ronde = re.findall(r"=== Ronde (\d+)/", isi)
    siklus = re.findall(r"--- Siklus (\d+)/", isi)
    epoch = re.findall(r"^epoch\s+(\d+)", isi, re.M)
    ppl = re.findall(r"loss validasi=[\d.]+ \(perplexity=([\d.]+)\)", isi)
    return (int(ronde[-1]) if ronde else None,
            int(epoch[-1]) if epoch else None,
            min(float(x) for x in ppl) if ppl else None,
            int(siklus[-1]) if siklus else None)


def mulai(nama):
    if nama not in EKSPERIMEN:
        sys.exit("eksperimen '%s' tidak dikenal. Lihat: python jalankan_lokal.py daftar" % nama)
    if hidup():
        sys.exit("ADA training yang masih jalan. Hentikan dulu: python jalankan_lokal.py henti")
    e = EKSPERIMEN[nama]
    val = e.get("val", VAL)
    for f in (e["train"], val, "train_gpu.exe"):
        if not os.path.exists(os.path.join(AKAR, f)):
            sys.exit("hilang: %s" % f)

    lanjut = os.path.exists(os.path.join(AKAR, ck(nama)))
    if lanjut:
        print("Checkpoint '%s' SUDAH ADA -- ini akan MELANJUTKAN, bukan mulai baru." % ck(nama))
        print("Kalau mau dari nol, hapus dulu checkpoints/model_%s*.bin" % nama)
        if input("lanjutkan? [y/N] ").strip().lower() != "y":
            sys.exit("dibatalkan")

    siklus = e.get("siklus", 1)
    ambang = e.get("ambang", 0.02)
    # seq_len bisa diatur per eksperimen; DEFAULT 128 supaya seluruh entri lama
    # menghasilkan string argumen yang identik persis dengan sebelumnya.
    seq = e.get("seq", 128)
    arg = "42 %s adam_cosine 0.08 %d 1.0 %d 1.0 0 %d %d %s %s %d %d %g" % (
        ck(nama), e["epoch"], seq, e["dm"], e["dff"], e["train"], val, e["nl"], siklus, ambang)
    # lr opsional (argumen ke-17). Hanya dipakai eksperimen fine-tuning; tanpa kunci ini
    # train_gpu memakai default lamanya, jadi eksperimen lama tetap terulang persis sama.
    #
    # vocab opsional (argumen ke-19). POSISIONAL, jadi kalau vocab dipakai TANPA lr,
    # lr tetap harus diisi supaya posisinya tidak bergeser -- diisi dengan default
    # train_gpu untuk resep ini (adam_cosine -> 0,001), sehingga perilakunya sama saja.
    # Argumen ke-17 (lr), ke-19 (vocab), ke-20 (kedalaman awal) semuanya POSISIONAL:
    # memakai yang belakang MEWAJIBKAN yang depan ikut terisi. Ditulis sebagai satu
    # rantai syarat, bukan cabang terpisah -- versi sebelumnya menambahkan lr DUA KALI
    # untuk entri yang punya `lr` DAN `mulai_dalam` tanpa `vocab`, sehingga seluruh
    # posisi argumen bergeser dan train_gpu membaca nilai yang salah TANPA galat.
    butuh_vocab = ("vocab" in e) or ("mulai_dalam" in e)
    butuh_lr = butuh_vocab or ("lr" in e)
    if butuh_lr:
        arg += " %g" % e.get("lr", 0.001)
    if butuh_vocab:
        arg += " %s" % e.get("vocab", "data/vocab_wiki.bpe")
    # kedalaman awal opsional (argumen ke-20). POSISIONAL, jadi lr DAN vocab harus ikut
    # terisi supaya posisinya tidak bergeser -- keduanya diisi default yang membuat
    # perilakunya identik dengan tanpa argumen (lr 0,001 untuk adam_cosine, vocab bawaan).
    #
    # Dipakai menguji KEDALAMAN pada parameter yang SAMA: sampai sekarang kedalaman cuma
    # bisa dicapai lewat growing antar ronde, yang me-restart cosine (terbukti merugikan)
    # dan menambah parameter sekaligus -- jadi kedalaman tidak pernah terpisah dari ukuran.
    if "mulai_dalam" in e:
        arg += " %d" % e["mulai_dalam"]
    print("d_model=%d d_ff=%d n_layer=%d epoch/siklus=%d" % (e["dm"], e["dff"], e["nl"], e["epoch"]))
    if siklus > 1:
        print("siklus : maks %d per kedalaman, tumbuh kalau perbaikan < %.0f%%" % (siklus, ambang*100))
    else:
        print("siklus : 1 (perilaku lama -- kedalaman langsung tumbuh tiap %d epoch)" % e["epoch"])
    print("korpus :", e["train"], "| validasi:", val)
    print("arg    :", arg)

    log = os.path.join(AKAR, logf(nama))
    # Log dibuka APPEND saat melanjutkan, jadi isinya sudah memuat header run
    # SEBELUMNYA. Tanpa mencatat offset ini, loop tunggu di bawah menemukan
    # "Resep:" milik run lama dan langsung kembali -- melaporkan sukses sebelum
    # proses barunya menulis apa pun, dan mencetak header run yang salah.
    awal = os.path.getsize(log) if (lanjut and os.path.exists(log)) else 0
    with open(log, "ab" if lanjut else "wb") as f:
        # path ABSOLUT wajib: CreateProcess Windows mencari executable di cwd
        # PROSES PEMANGGIL, bukan di `cwd=` yang diberikan -- "train_gpu.exe" saja
        # gagal dengan WinError 2 kalau skrip dipanggil dari direktori lain.
        subprocess.Popen([os.path.join(AKAR, "train_gpu.exe")] + arg.split(),
                         cwd=AKAR, stdout=f, stderr=f,
                         creationflags=subprocess.DETACHED_PROCESS
                         | subprocess.CREATE_NEW_PROCESS_GROUP)
    print()
    print("diluncurkan terlepas dari terminal ini. Menunggu baris 'Resep:'...")
    batas = time.time() + 1800          # tokenisasi 40-80 MB bisa belasan menit
    while time.time() < batas:
        time.sleep(5)
        isi = baca(log)[awal:]              # HANYA bagian yang ditulis run ini
        if "Resep:" in isi:
            print(isi[:1400])
            if "split=EKSPLISIT" not in isi:
                print()
                print("!! TIDAK ada split=EKSPLISIT -- binari lama, hasilnya TIDAK SAH.")
                print("   Hentikan (python jalankan_lokal.py henti) dan bangun ulang train_gpu.exe.")
            return
        if not hidup():
            print(isi[-2000:] if isi else "(belum menulis apa pun ke log)")
            print()
            print("!! Proses MATI sebelum training mulai.")
            return
    print("Baris 'Resep:' belum muncul. Kalau masih tahap Encode, cukup ditunggu:")
    print("  python jalankan_lokal.py log %s" % nama)


def _ckpt_terakhir(nama):
    return "checkpoints/model_%s_terakhir.bin" % nama


def jaga(nama):
    """Proses penjaga: hentikan training BEGITU titik berhenti aman tercapai.

    KENAPA BUKAN DI BATAS RONDE. Resume train_gpu membaca `ronde_mulai = cfg.n_layer`
    dari checkpoint _terakhir. Di akhir Ronde 1 file itu masih n_layer=1, karena blok
    kedua baru ditambahkan SAAT Ronde 2 mulai dan baru ikut tersimpan sesudah epoch 1
    Ronde 2 selesai. Berhenti tepat di batas ronde = melanjutkan mengulang SELURUH
    Ronde 1.

    Deteksinya lewat UKURAN file _terakhir, bukan parsing log: checkpoint 2 blok lebih
    besar dari 1 blok, jadi tumbuhnya ukuran adalah bukti langsung bahwa n_layer=2
    sudah tersimpan. Tidak bisa salah baca teks log.

    Ongkosnya: 1 epoch Ronde 2 (~45 menit) akan diulang saat dilanjutkan nanti.
    Itu harga termurah yang tersedia -- alternatifnya mengulang 16 epoch Ronde 1.
    """
    tk = _ckpt_terakhir(nama)
    catatan = "penjaga_%s.txt" % nama

    def tulis(pesan):
        with open(catatan, "a", encoding="utf-8") as f:
            f.write("%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), pesan) + chr(10))

    while not os.path.exists(tk):
        if not hidup():
            tulis("training berhenti sebelum checkpoint _terakhir ada -- penjaga keluar")
            return
        time.sleep(60)
    dasar = os.path.getsize(tk)
    tulis("mengawasi %s (ukuran 1 blok = %d byte)" % (tk, dasar))

    while True:
        if not hidup():
            tulis("training berhenti sendiri -- penjaga keluar tanpa berbuat apa-apa")
            return
        ukuran = os.path.getsize(tk)
        if ukuran > dasar:
            tulis("ukuran naik %d -> %d byte = n_layer=2 SUDAH tersimpan" % (dasar, ukuran))
            time.sleep(20)                     # beri jeda supaya penulisan benar-benar tuntas
            subprocess.run(["taskkill", "/IM", "train_gpu.exe", "/F"], capture_output=True)
            tulis("training DIHENTIKAN di titik aman. Lanjutkan dengan: "
                  "python jalankan_lokal.py mulai %s" % nama)
            return
        time.sleep(60)


def pasang_penjaga(nama):
    if not hidup():
        sys.exit("tidak ada training yang jalan.")
    subprocess.Popen([sys.executable, os.path.join(AKAR, "jalankan_lokal.py"), "_jaga", nama],
                     cwd=AKAR, creationflags=subprocess.DETACHED_PROCESS
                     | subprocess.CREATE_NEW_PROCESS_GROUP)
    time.sleep(2)
    print("Penjaga dipasang (proses terpisah, tahan tertutupnya terminal).")
    print()
    print("Ia akan menghentikan training OTOMATIS sesudah epoch 1 Ronde 2 tersimpan --")
    print("titik berhenti termurah yang ada. Berhenti tepat di batas ronde TIDAK bisa:")
    print("checkpoint di sana masih n_layer=1, jadi melanjutkan akan mengulang Ronde 1.")
    print()
    print("Pantau keputusannya di: penjaga_%s.txt" % nama)
    print("Batalkan dengan menutup proses python penjaga di Task Manager.")


def pantau(nama, jeda=120):
    log = logf(nama)
    if not os.path.exists(log):
        sys.exit("%s tidak ada -- belum pernah diluncurkan." % log)
    print("Ctrl-C aman: menghentikan pemantauan saja, training terus jalan.")
    print()
    dilihat = 0
    while True:
        baris = [b for b in baca(log).splitlines()
                 if b.startswith("epoch") or "Ronde" in b or "TERBAIK" in b or "Selesai" in b]
        for b in baris[dilihat:]:
            print(b, flush=True)
        dilihat = len(baris)
        if not hidup():
            r, ep, p, sk = posisi(nama)
            print()
            print("=== proses selesai === (ronde %s epoch %s, terbaik %s)" % (r, ep, p))
            return
        time.sleep(jeda)


def status():
    print("training jalan:", "YA" if hidup() else "tidak")
    print()
    for nama in EKSPERIMEN:
        if not os.path.exists(logf(nama)):
            continue
        r, ep, p, sk = posisi(nama)
        selesai = "Selesai" in baca(logf(nama))
        print("%-10s ronde %s%s epoch %s | terbaik %s | %s"
              % (nama, r, (" siklus %s" % sk) if sk else "", ep, p,
                 "SELESAI" if selesai else "berjalan/terhenti"))
        if not selesai:
            st = "checkpoints/model_%s_state.bin" % nama
            if os.path.exists(st):
                print("           (aman dihentikan kapan saja -- state per-epoch ada, %.0f MB)"
                      % (os.path.getsize(st) / 1048576))
            else:
                print("           (BELUM ada file state -- binari lama? berhenti = ulang ronde)")


def lihat_log(nama):
    isi = baca(logf(nama))
    if not isi:
        sys.exit("%s belum ada." % logf(nama))
    baris = isi.splitlines()
    print("=== HEADER ===")
    print("\n".join(baris[:25]))
    print()
    print("=== TERKINI (dari %d baris) ===" % len(baris))
    print("\n".join(baris[-20:]))
    print()
    print("split EKSPLISIT :", "split=EKSPLISIT" in isi)
    print("selesai         :", "Selesai" in isi)


def henti():
    """Aman kapan saja sejak resume per-epoch ada -- lihat catatan di atas."""
    if not hidup():
        print("tidak ada training yang jalan.")
        return
    subprocess.run(["taskkill", "/IM", "train_gpu.exe", "/F"], capture_output=True)
    time.sleep(2)
    print("dihentikan." if not hidup() else "GAGAL menghentikan -- coba Task Manager.")


def hasil():
    import glob
    import json
    acuan = {}
    if os.path.exists("acuan_bersih80.json"):
        acuan = json.load(open("acuan_bersih80.json"))
    print("mengevaluasi di %s (butuh ~1 menit per checkpoint)..." % VAL)
    print()
    baris = dict(acuan)
    for c in sorted(glob.glob("checkpoints/model_*.bin")):
        if c.endswith("_terakhir.bin") or os.path.basename(c) in baris:
            continue
        h = subprocess.run([os.path.join(AKAR, "eval_checkpoint.exe"), c, VAL], cwd=AKAR,
                           capture_output=True, text=True)
        m = re.search(r"PERPLEXITY[ =]+([\d.]+)", h.stdout)
        if m:
            baris[os.path.basename(c)] = float(m.group(1))
    print("%-34s %12s" % ("checkpoint", "val_bersih80"))
    print("-" * 48)
    for n, v in sorted(baris.items(), key=lambda x: -x[1]):
        print("%-34s %12.1f" % (n, v))


def daftar():
    print("%-10s %-9s %-26s %s" % ("nama", "d_model", "korpus", "catatan"))
    print("-" * 92)
    for n, e in EKSPERIMEN.items():
        tanda = " [ada checkpoint]" if os.path.exists(ck(n)) else ""
        print("%-10s %-9d %-26s %s%s" % (n, e["dm"], e["train"], e["catatan"], tanda))


if __name__ == "__main__":
    os.chdir(AKAR)
    perintah = sys.argv[1] if len(sys.argv) > 1 else "status"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if perintah == "daftar":
        daftar()
    elif perintah == "mulai":
        mulai(arg or sys.exit("sebutkan eksperimennya, mis: mulai d160_40"))
    elif perintah == "pantau":
        pantau(arg or sys.exit("sebutkan eksperimennya"))
    elif perintah == "log":
        lihat_log(arg or sys.exit("sebutkan eksperimennya"))
    elif perintah == "status":
        status()
    elif perintah == "henti":
        henti()
    elif perintah == "henti_di_titik_aman":
        pasang_penjaga(arg or sys.exit("sebutkan eksperimennya"))
    elif perintah == "_jaga":
        jaga(arg)
    elif perintah == "hasil":
        hasil()
    else:
        print(__doc__)
