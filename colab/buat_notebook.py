"""Bangun notebook Colab pilot pembangkit korpus (semua benih DITANAM, tanpa unggah berkas).

Pakai: python colab/buat_notebook.py   -> colab/alicebrain_pilot.ipynb
"""
import io
import json
import os

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(AKAR, "data")
KELUAR = os.path.join(AKAR, "colab", "alicebrain_pilot.ipynb")

MODEL = [
    # (hf id, nama pendek). ID ditulis dari ingatan -- kalau salah, sel model itu gagal dengan
    # pesan jelas dan sel lain tetap jalan.
    ("GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct", "sahabatai9b"),
    ("google/gemma-2-9b-it", "gemma2_9b"),
    ("Qwen/Qwen2.5-7B-Instruct", "qwen25_7b"),
]

SITUASI = [
    "bertanya arah atau lokasi", "meminta tolong", "merencanakan sesuatu bersama", "mengeluh soal masalah kecil",
    "menawar harga", "menceritakan kejadian hari ini", "menanyakan kabar teman lama", "memberi saran",
    "membandingkan dua pilihan", "menjelaskan sebab sesuatu", "melaporkan barang rusak", "bercanda santai",
    "menanyakan jadwal", "mengoreksi informasi yang keliru", "minta maaf dan menjelaskan", "mengajak ikut acara",
    "menghibur teman yang sedih", "berdebat ringan soal selera", "menanyakan cara melakukan sesuatu",
    "berkenalan dengan orang baru",
]
# 1 Okt 2026 (produksi tahap 2): 130 topik lama sudah dipakai ~770x masing-masing; tahap 2 memakai topik BARU
# (data/topik_tambahan.txt, ditulis Claude, kehidupan pribadi & sehari-hari) dan situasi lama + baru ini, supaya
# data tambahan menambah KERAGAMAN, bukan lebih banyak percakapan serupa.
SITUASI_TAMBAHAN = [
    "curhat soal masalah pribadi", "merayakan kabar gembira", "mengeluh soal kejadian sial", "minta pendapat jujur",
    "membujuk teman yang ragu", "menolak ajakan dengan sopan", "menceritakan rencana ke depan",
    "bertanya pengalaman orang lain", "menyemangati teman sebelum acara penting", "bernostalgia masa kecil",
    "membahas berita yang sedang ramai", "minta tolong mengingatkan sesuatu", "berbagi tips yang baru dipelajari",
    "menanyakan rekomendasi", "menyesali keputusan kecil", "bertukar cerita lucu", "membandingkan harga",
    "mengatur janji temu", "menenangkan teman yang panik", "mengobrol santai sebelum tidur",
]

ATURAN_MAKNA = """Kamu menulis data latih untuk model bahasa Indonesia kecil yang sedang belajar MAKNA kalimat:
kalimat dengan kata BERBEDA bisa bermakna SAMA, dan kalimat dengan kata nyaris SAMA bisa bermakna BERBEDA.
Mutu label jauh lebih penting daripada jumlah.

Per butir tulis 5 kolom dipisah TAB: kategori, S, P, K, K2.
- S : kalimat alami bahasa Indonesia, 4-18 kata.
- P : maknanya PERSIS SAMA dengan S, tetapi kata/susunannya BERBEDA sejauh mungkin (aktif<->pasif,
  "tidak X" <-> antonim, "semua" <-> "tak satu pun ... yang tidak", dsb.), bukan sekadar satu sinonim.
- K : kata-katanya NYARIS SAMA dengan S (ubah/tambah/buang hanya 1-2 kata atau tukar urutan), tetapi
  maknanya BERBEDA secara jelas.
- K2: maknanya PERSIS SAMA dengan K, tetapi kata/susunannya berbeda dari K.
Cek: P = S? YA. K = S? TIDAK. K2 = K? YA. K2 = S? TIDAK. Kalau ragu, jangan tulis butirnya.

Kategori:
- negasi : K membalik kebenaran lewat tidak/belum/bukan/tak atau pasangan komplementer (buka/tutup,
  ingat/lupa, menang/kalah, hadir/absen, terima/tolak). P boleh memakai negasi juga ("tidak lupa" = "ingat").
- kuantor: semua/setiap/tidak ada/tak satu pun/beberapa/sebagian besar/hanya satu/kecuali. K mengubah jumlahnya.
- banding: perbandingan dua hal. K menukar dua hal yang dibandingkan atau membalik arah; P mengungkapkan
  perbandingan yang sama dari sisi lain ("A lebih tua dari B" -> "B lebih muda dari A").
- peran  : siapa melakukan apa kepada siapa. K menukar pelaku dan penerima; P memakai pasif, kalimat
  "yang ... adalah ...", atau kata kerja kebalikan (memberi<->menerima, menjual<->membeli).

LARANGAN:
1. Tidak ada urutan waktu: jangan pakai sebelum, sesudah, setelah, seusai, kemudian, atau "lalu" dalam
   arti "terus" (boleh "tahun lalu").
2. Tidak ada hubungan kekerabatan/jabatan sebagai inti makna: jangan pola "X adalah/itu kakak/adik/ayah/
   ibu/guru/murid/nenek/kakek/anak/bos/atasan/bawahan/paman/bibi/sepupu/istri/suami/pacar/tetangga Y";
   jangan pakai kata cucu, atasan, bawahan, majikan.
3. Pasangan ambigu dilarang: "beberapa" lawan "tidak semua"; "suka" lawan "benci"; "Semua X tidak Y".
4. Tanpa tag, emoji, nomor urut, atau penjelasan.
Keragaman: nama orang/benda/tempat bervariasi; separuh ragam baku, separuh santai (nggak, udah, aja, kok),
konsisten dalam satu butir; variasikan bentuk kalimat (pernyataan, pertanyaan, perintah, majemuk)."""


# SFT Alice (30 Sep 2026): kategori pesan pengguna -> keterangan untuk prompt. Kategori disusun dari JENIS
# pesan yang dipakai orang saat mengobrol dengan Alice (bukan dari isi pesan uji v5).
KATEGORI_SFT = [
    ["cerita_baik", "pengguna menceritakan kejadian baik atau kabar gembira yang baru dialami"],
    ["cerita_buruk", "pengguna menceritakan kejadian buruk, sial, atau menyebalkan yang baru dialami"],
    ["curhat", "pengguna mencurahkan perasaan (sedih, cemas, kesepian, kecewa, bingung soal hidup)"],
    ["minta_pendapat", "pengguna meminta pendapat Alice atau menyuruh memilih di antara dua hal"],
    ["minta_saran", "pengguna meminta saran, tips, atau cara melakukan sesuatu"],
    ["minta_ide", "pengguna meminta ide (nama, hadiah, kegiatan, menu, dan sejenisnya)"],
    ["sapaan", "sapaan pagi/siang/malam, menanyakan kabar, atau pamit mau pergi/tidur"],
    ["tanya_alice", "pengguna bertanya tentang Alice sendiri: kesukaan, kebiasaan, perasaan, sedang apa"],
    ["kabar_fisik", "pengguna mengabarkan kondisi badan: capek, lapar, ngantuk, sakit ringan, kepanasan"],
    ["rencana", "pengguna menceritakan rencana atau niat yang akan dilakukan"],
    ["tanya_pengetahuan", "pengguna bertanya 'kenapa' atau 'bagaimana' tentang pengetahuan umum sehari-hari"],
    ["terima_kasih", "pengguna berterima kasih, memuji Alice, atau menutup obrolan dengan hangat"],
]


def baca_sft_contoh():
    out = []
    for b in io.open(os.path.join(DATA, "benih_sft_alice.tsv"), encoding="utf-8").read().splitlines()[1:]:
        x = b.split("\t")
        if len(x) == 3 and all(s.strip() for s in x):
            out.append([s.strip() for s in x])
    return out


def baca_dialog():
    out = []
    for b in io.open(os.path.join(DATA, "benih_claude.txt"), encoding="utf-8").read().split("\n\n"):
        x = [t for t in b.strip().split("\n") if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def sel_kode(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def sel_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main():
    dialog = baca_dialog()
    makna = io.open(os.path.join(DATA, "benih_makna.tsv"), encoding="utf-8").read().splitlines()[1:]
    ragam = MODE == "ragam"
    tahap6 = MODE == "produksi6"   # 22 Des 2026: alur & opsi generator tahap 5 persis, topik tahap 6 baru
    tahap5 = MODE in ("produksi5", "ragam", "produksi6")   # ragam: topik & situasi SAMA dgn tahap 5
    tahap4 = MODE == "produksi4"
    tahap3 = MODE == "produksi3"
    tahap2 = MODE in ("produksi2", "produksi3", "produksi4", "produksi5", "produksi6", "ragam")   # tahap 3-6 memakai alur tahap 2
    sumber_topik = (os.path.join(DATA, "topik_tahap4.txt") if tahap4 else
                    os.path.join(DATA, "topik_luas.txt") if tahap3 else
                    os.path.join(DATA, "topik_tambahan.txt") if tahap2 else os.path.join(DATA, "makna_claude", "topik.txt"))
    baca_topik = lambda f: [t.strip() for t in io.open(f, encoding="utf-8-sig").read().splitlines() if t.strip()]
    if tahap6:
        # 843 topik BARU tahap 6 (bobot 2) + tahap 5 (1.142) + tahap 4 (1.575), bobot 1. Semua bebas tema uji v6 & v7;
        # tahap 6 tersaring dari kembar/mirip (Jaccard >= 0,67) terhadap semua daftar topik lama.
        topik_baru = baca_topik(os.path.join(DATA, "topik_tahap6.txt"))
        topik = (topik_baru * 2 + baca_topik(os.path.join(DATA, "topik_tahap5.txt"))
                 + baca_topik(os.path.join(DATA, "topik_tahap4.txt")))
    elif tahap5:
        # 1.142 topik BARU (bobot 2) + 1.575 topik tahap 4 (bobot 1): keduanya sudah bebas tema uji v6 & v7.
        # topik_luas/tambahan/tahap-1 TIDAK dipakai ulang -- belum disaring dari tema v7 (olahraga, mancanegara).
        topik_baru = baca_topik(os.path.join(DATA, "topik_tahap5.txt"))
        topik = topik_baru * 2 + baca_topik(os.path.join(DATA, "topik_tahap4.txt"))
    else:
        topik = baca_topik(sumber_topik)
    situasi = SITUASI + SITUASI_TAMBAHAN if tahap2 else SITUASI
    sft_contoh = baca_sft_contoh()
    topik_fakta = baca_topik(os.path.join(DATA, "topik_fakta.txt"))
    benih_py = ("DIALOG = %s\nMAKNA = %s\nTOPIK = %s\nSITUASI = %s\nATURAN_MAKNA = %s\n"
                "SFT_CONTOH = %s\nKATEGORI_SFT = %s\nTOPIK_FAKTA = %s\n"
                % (json.dumps(dialog, ensure_ascii=False), json.dumps(makna, ensure_ascii=False),
                   json.dumps(topik, ensure_ascii=False), json.dumps(situasi, ensure_ascii=False),
                   json.dumps(ATURAN_MAKNA, ensure_ascii=False), json.dumps(sft_contoh, ensure_ascii=False),
                   json.dumps(KATEGORI_SFT, ensure_ascii=False), json.dumps(topik_fakta, ensure_ascii=False)))
    gen_py = io.open(os.path.join(AKAR, "colab", "gen_colab.py"), encoding="utf-8").read()

    produksi = MODE in ("produksi", "produksi2", "produksi3", "produksi4", "produksi5", "produksi6")
    sft = MODE == "sft"
    fakta = MODE == "fakta"
    folder = "ragam" if ragam else "fakta" if fakta else "sft" if sft else ("produksi" if produksi else "pilot")
    judul = (JUDUL_RAGAM if ragam else
             "# AliceBrain -- FAKTA BERPARAFRASE (pengetahuan umum, Sahabat-AI)\n\n"
             "Uji dosis 9 Nov: model 9 jt bisa mengingat fakta di pertanyaan baru kalau fakta itu dilatih lewat banyak parafrase "
             "(0%% -> 53%%). Data ini: 1 panggilan = 5 fakta satu subjek (%d subjek, data/topik_fakta.txt), tiap fakta = jawaban + "
             "kata kunci + 6 pertanyaan berbeda.\n"
             "Runtime: **L4 GPU**. Sel 1-3 sekali per sesi. Lalu **PILOT dulu** (40 panggilan = ~200 fakta, beberapa menit) -- "
             "**BERHENTI**, unduh `fakta_pilot_fakta.jsonl` + `fakta_pilot_stat.json` untuk dinilai buta mutunya sebelum produksi.\n"
             "Produksi: 1 potongan x 400 panggilan (~2.000 fakta) ke `MyDrive/alicebrain_colab/fakta/`. Terputus? Jalankan ulang sel "
             "itu -- melanjutkan.\n" % len(topik_fakta)
             if fakta else
             ("# AliceBrain -- data SFT obrolan pengguna <-> Alice (Sahabat-AI)\n\n"
             "Pasangan LEPAS (pesan pengguna -> balasan Alice) dalam 12 kategori (cerita baik/buruk, curhat, minta "
             "pendapat/saran/ide, sapaan, tanya soal Alice, kondisi badan, rencana, pengetahuan, terima kasih).\n"
             "Runtime: **L4 GPU**. Sel 1-3 sekali per sesi. Lalu **PILOT dulu** (100 panggilan = ~1.000 pasangan, "
             "~5-10 menit) -- **BERHENTI** dan unduh `sft_pilot_sft.jsonl` untuk dinilai buta sebelum produksi.\n"
             "Produksi: 5 potongan x 2.000 panggilan (~20.000 pasangan per potongan) ke "
             "`MyDrive/alicebrain_colab/sft/`. Terputus? Jalankan ulang sel potongan itu -- melanjutkan.\n"
             if sft else
             "# AliceBrain -- PRODUKSI TAHAP 6 korpus dialog: DATA UNIK untuk L4 d520 (Sahabat-AI)\n\n"
             "k5 = 113,4 jt token = hanya 6,6 token/param untuk L4 d520 (17,2 jt). Resep tahap 5 PERSIS (generator, prompt, "
             "situasi, kv-fp8, batch 1.024); yang baru hanya topik: %d topik BARU (data/topik_tahap6.txt, bobot 2) + topik "
             "tahap 5 & 4 (bobot 1), semua tanpa tema uji v6 & v7. Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu "
             "**satu sel potongan per kali** (potongan 61-%d, ~46 menit & ~4 CU per potongan). **Sesudah potongan 61, "
             "BERHENTI** dan kirim isi `prod_p61_stat.json` + unduh `prod_p61_dialog.jsonl` -- dicek kecepatan & mutunya "
             "sebelum lanjut. Berkas ke `MyDrive/alicebrain_colab/produksi/`. Terputus? Jalankan ulang sel potongan itu -- "
             "melanjutkan.\n" % (len(topik_baru), 60 + N_POTONGAN6)
             if tahap6 else
             "# AliceBrain -- PRODUKSI TAHAP 5 korpus dialog: DATA UNIK untuk d464 (Sahabat-AI)\n\n"
             "Uji v24: d464 (8,9 jt) di korpus k4 (7,9 token unik/param) memberi KEFASIHAN tapi belum NYAMBUNG -> "
             "tambah data unik (target ~20 token/param). Topik: %d topik BARU (data/topik_tahap5.txt, bobot 2) + topik "
             "tahap 4 (bobot 1), semua tanpa tema uji v6 & v7. Situasi & prompt SAMA dengan tahap 2-4.\n"
             "**BARU: cache KV fp8 + 1.024 permintaan per putaran** (tahap 1-4: 358 token/dtk, dibatasi cache KV). "
             "Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu **satu sel potongan per kali** (potongan 37-%d). "
             "**Sesudah potongan 37, BERHENTI** dan kirim isi `prod_p37_stat.json` -- dari situ kecepatan & CU per "
             "potongan dihitung. Berkas ke `MyDrive/alicebrain_colab/produksi/`. Terputus? Jalankan ulang sel potongan "
             "itu -- melanjutkan.\n" % (len(topik_baru), 36 + N_POTONGAN5)
             if tahap5 else
             "# AliceBrain -- PRODUKSI TAHAP 4 korpus dialog: DATA UNIK untuk d232 (Sahabat-AI)\n\n"
             "Uji v16/v17: mengulang data yang sama (SFT 2 epoch, pretraining 8 epoch) tidak menaikkan bicara di topik "
             "asing. Tahap 4 menambah DATA UNIK (d232: 17,2 -> ~22 token/param). %d topik BARU (data/topik_tahap4.txt: "
             "kejadian kecil sehari-hari, profesi & layanan, sekolah, usaha kecil, kos & rumah, keluarga, kampung & desa, "
             "kesehatan ringan, kuliner rumahan, perjalanan darat-laut...), SENGAJA tanpa tema uji v6 (luar angkasa, hewan, "
             "fenomena alam) DAN v7 (kuliner/budaya mancanegara, olahraga dunia, cara kerja benda). Situasi sama dengan "
             "tahap 2-3. Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu **satu sel potongan per kali** (potongan "
             "28-%d, ~72 menit & ~5,8 CU per potongan). Berkas ke `MyDrive/alicebrain_colab/produksi/`. Terputus? "
             "Jalankan ulang sel potongan itu -- melanjutkan.\n" % (len(topik), 27 + N_POTONGAN4)
             if tahap4 else
             "# AliceBrain -- PRODUKSI TAHAP 3 korpus dialog: CAKUPAN LUAS (Sahabat-AI)\n\n"
             "Uji v14: model menghafal pola per topik; di topik asing nyambung runtuh ke ~10%%. Tahap 3 menguji apakah "
             "CAKUPAN TOPIK yang jauh lebih luas membuat model menggeneralisasi. %d topik BARU (data/topik_luas.txt: profesi, "
             "sekolah & kampus, kantor, administrasi, rumah tangga, kuliner daerah, olahraga, seni budaya, transportasi, "
             "kesehatan, daerah di Indonesia, tradisi, keuangan, UMKM, nostalgia...), SENGAJA tanpa tema pesan uji v6 "
             "(luar angkasa, hewan, fenomena alam, fiksi ilmiah) supaya v6 tetap mengukur GENERALISASI. ~90 percakapan/"
             "topik. Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu **satu sel potongan per kali** (potongan 21-%d, "
             "~72 menit & ~5,8 CU per potongan). Berkas ke `MyDrive/alicebrain_colab/produksi/`. Terputus? Jalankan ulang "
             "sel potongan itu -- melanjutkan.\n" % (len(topik), 20 + N_POTONGAN3)
             if tahap3 else
             "# AliceBrain -- PRODUKSI TAHAP 2 korpus dialog (Sahabat-AI)\n\n"
             "Tambahan data untuk menguji 'kekurangan data' (uji bicara v12: d464 = d232 di korpus 23 jt token).\n"
             "TOPIK BARU (%d, kehidupan pribadi & sehari-hari) + %d situasi (20 lama + 20 baru) supaya data tambahan "
             "menambah KERAGAMAN. Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu jalankan **satu sel potongan per "
             "kali** (potongan 11-%d, ~1,1 jam & ~5,4 CU per potongan). Berkas ke `MyDrive/alicebrain_colab/produksi/`. "
             "Terputus? Jalankan ulang sel potongan itu -- melanjutkan.\n" % (len(topik), len(situasi), 10 + N_POTONGAN2)
             if tahap2 else
             "# AliceBrain -- PRODUKSI korpus dialog (Sahabat-AI)\n\n"
             "Model dipilih lewat pilot buta 27 Sep: Sahabat-AI 9B, dialog nyambung 96% / wajar 100%.\n"
             "Runtime: **L4 GPU**. Sel 1-3 dijalankan sekali per sesi; lalu jalankan **satu sel potongan "
             "per kali**. Tiap potongan = 10.000 percakapan ke berkas sendiri di Drive "
             "`MyDrive/alicebrain_colab/produksi/`. Terputus di tengah? Jalankan ulang sel potongan itu -- "
             "melanjutkan tanpa mengulang.\n\n"
             "**Sesudah potongan 1, BERHENTI** dan kirim isi `prod_p01_stat.json` -- dari situ biaya compute "
             "unit per potongan dihitung sebelum lanjut.\n"
             if produksi else
             "# AliceBrain -- PILOT pemilihan model pembangkit korpus\n\n"
             "Runtime: **L4 GPU** (Runtime -> Change runtime type -> L4).\n"
             "Jalankan sel berurutan. Tiap model jalan di proses sendiri; hasil ditulis bertahap ke "
             "Google Drive `MyDrive/alicebrain_colab/pilot/`, jadi kalau terputus cukup jalankan ulang sel "
             "model itu -- yang sudah jadi dilewati.\n\n"
             "Perkiraan: ~40-60 menit L4 total (~4-5 compute unit).\n"))
    sel = [
        sel_md(judul),
        sel_kode("from google.colab import drive\ndrive.mount('/content/drive')\n"
                 "KELUAR = '/content/drive/MyDrive/alicebrain_colab/%s'\n"
                 "import os; os.makedirs(KELUAR, exist_ok=True); print(KELUAR)\n" % folder),
        sel_md("## 1. Pasang vLLM (~3-5 menit)\n"
               "Kalau muncul peringatan untuk *restart runtime*, lakukan, lalu jalankan ulang sel Drive di atas "
               "(sel ini tidak perlu diulang).\n"),
        # torchaudio bawaan Colab dibangun untuk CUDA 12.x; vLLM menaikkan torch ke build CUDA lain ->
        # transformers mengimpor torchaudio dan gagal ("compiled with different CUDA versions").
        # Kita tak memakai audio sama sekali, jadi torchaudio dicabut.
        sel_kode("!pip install -q vllm\n!pip uninstall -y -q torchaudio\n"
                 "!nvidia-smi | head -4\n"
                 "!python -c \"import torch, vllm; print('torch', torch.__version__, '| cuda', torch.version.cuda, "
                 "'| GPU ok:', torch.cuda.is_available(), '| vllm', vllm.__version__)\"\n"),
        sel_md("## 2. Token Hugging Face\n"
               "Model Gemma & Sahabat-AI **berpagar**: buka halaman modelnya di huggingface.co, klik setuju "
               "lisensi, lalu buat token *read* di Settings -> Access Tokens. Tempel saat diminta.\n"),
        sel_kode("from huggingface_hub import login\nlogin()\n"),
        sel_md("## 3. Tulis skrip (benih ditanam di sini)\n"),
        sel_kode("%%writefile /content/benih.py\n" + benih_py),
        sel_kode("%%writefile /content/gen_colab.py\n" + gen_py),
    ]
    if ragam:
        sel.append(sel_md("## 4. Lima lengan pilot (jalankan SATU sel per kali, urutan bebas)\n"
                          "Tiap lengan 2.000 percakapan; topik & situasi sama dengan produksi tahap 5, benih sama (seed 901) "
                          "supaya topik/situasi tiap lengan sebanding. Kalau satu lengan gagal memuat model, catat pesan "
                          "galatnya dan lanjut ke lengan lain.\n"
                          "Kalau gagal saat memuat model dengan pesan soal `kv_cache_dtype`/fp8/FlashInfer: ubah `--kv-fp8 1` "
                          "jadi `--kv-fp8 0` di sel itu dan jalankan ulang.\n"))
        for hf, nama, opsi, ket in LENGAN_RAGAM:
            sel.append(sel_md("### %s\n%s\n" % (nama, ket)))
            sel.append(sel_kode("%%%%cd /content\n!python gen_colab.py --model %s --nama %s --keluar \"$KELUAR\" "
                                "--n-dialog 2000 --n-makna 0 --seed 901 --batch 1024 --kv-fp8 1 --mem 0.92 %s\n"
                                "!cat \"$KELUAR\"/%s_stat.json\n!head -c 1200 \"$KELUAR\"/%s_dialog.jsonl\n"
                                % (hf, nama, opsi, nama, nama)))
        sel.append(sel_md("## 5. Unduh\nUnduh semua `ragam_*_dialog.jsonl` dan `ragam_*_stat.json` dari "
                          "`MyDrive/alicebrain_colab/ragam/` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_ragam\\`.\n"))
        sel.append(sel_kode("!ls -la \"$KELUAR\"\n!wc -l \"$KELUAR\"/*_dialog.jsonl\n"))
    elif fakta:
        sel.append(sel_md("## 4. PILOT (jalankan ini dulu, lalu BERHENTI)\n"
                          "PILOT 2 (prompt diperketat 12 Nov sesudah pilot 1: benar 75%, pertanyaan sah 82%). 40 panggilan x 5 "
                          "fakta. Unduh `fakta_pilot2_fakta.jsonl` + `fakta_pilot2_stat.json` ke "
                          "`D:\\Project Pribadi\\AliceBrain\\data\\colab_fakta\\`.\n"))
        sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama fakta_pilot2 --keluar \"$KELUAR\" "
                            "--n-dialog 0 --n-makna 0 --n-fakta 40 --seed 502 --batch 40\n"
                            "!cat \"$KELUAR\"/fakta_pilot2_stat.json\n!head -c 2500 \"$KELUAR\"/fakta_pilot2_fakta.jsonl\n"
                            % MODEL_PRODUKSI))
        sel.append(sel_md("## 5. Produksi (SESUDAH pilot lolos)\n400 panggilan (~2.000 fakta), 256 permintaan paralel.\n"))
        sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama fakta_p01 --keluar \"$KELUAR\" "
                            "--n-dialog 0 --n-makna 0 --n-fakta 400 --seed 501 --batch 256\n"
                            "!cat \"$KELUAR\"/fakta_p01_stat.json\n" % MODEL_PRODUKSI))
        sel.append(sel_md("## 6. Unduh\nUnduh `fakta_*_fakta.jsonl` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_fakta\\`.\n"))
        sel.append(sel_kode("!ls -la \"$KELUAR\"\n!wc -l \"$KELUAR\"/*_fakta.jsonl\n"))
    elif sft:
        sel.append(sel_md("## 4. PILOT (jalankan ini dulu, lalu BERHENTI)\n"
                          "100 panggilan x 10 pasangan. Unduh `sft_pilot_sft.jsonl` + `sft_pilot_stat.json` ke "
                          "`D:\\Project Pribadi\\AliceBrain\\data\\colab_sft\\`.\n"))
        sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama sft_pilot --keluar \"$KELUAR\" "
                            "--n-dialog 0 --n-makna 0 --n-sft 100 --seed 300 --batch 100\n"
                            "!cat \"$KELUAR\"/sft_pilot_stat.json\n!head -c 1500 \"$KELUAR\"/sft_pilot_sft.jsonl\n"
                            % MODEL_PRODUKSI))
        sel.append(sel_md("## 5. Produksi (SESUDAH pilot lolos; jalankan SATU potongan per kali)\n"))
        for i in range(1, N_POTONGAN_SFT + 1):
            sel.append(sel_md("### Potongan SFT %d\n" % i))
            sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama sft_p%02d --keluar \"$KELUAR\" "
                                "--n-dialog 0 --n-makna 0 --n-sft 2000 --seed %d --batch 256\n"
                                "!cat \"$KELUAR\"/sft_p%02d_stat.json\n" % (MODEL_PRODUKSI, i, 300 + i, i)))
        sel.append(sel_md("## 6. Unduh\nUnduh `sft_p*_sft.jsonl` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_sft\\`.\n"))
        sel.append(sel_kode("!ls -la \"$KELUAR\"\n!wc -l \"$KELUAR\"/*_sft.jsonl\n"))
    elif produksi:
        sel.append(sel_md("## 4. Potongan produksi (jalankan SATU per kali)\n"
                          "Tiap potongan: 10.000 percakapan, 256 permintaan paralel, benih berbeda per potongan.\n"))
        rentang = (range(61, 61 + N_POTONGAN6) if tahap6 else range(37, 37 + N_POTONGAN5) if tahap5 else range(28, 28 + N_POTONGAN4) if tahap4 else range(21, 21 + N_POTONGAN3) if tahap3 else range(11, 11 + N_POTONGAN2) if tahap2
                   else range(1, N_POTONGAN + 1))
        opsi_gen = "--batch 1024 --kv-fp8 1 --mem 0.92" if tahap5 else "--batch 256"
        for i in rentang:
            sel.append(sel_md("### Potongan %d%s\n" % (i, " -- sesudah ini BERHENTI, kirim stat-nya"
                                                       if i == (61 if tahap6 else 37 if tahap5 else 1) else "")
                              + ("Kalau gagal saat memuat model dengan pesan soal `kv_cache_dtype`/fp8/FlashInfer: "
                                 "ubah `--kv-fp8 1` jadi `--kv-fp8 0` di sel ini dan jalankan ulang.\n"
                                 if tahap5 and i == (61 if tahap6 else 37) else "")))
            sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama prod_p%02d --keluar \"$KELUAR\" "
                                "--n-dialog 10000 --n-makna 0 --seed %d %s\n"
                                "!cat \"$KELUAR\"/prod_p%02d_stat.json\n" % (MODEL_PRODUKSI, i, 100 + i, opsi_gen, i)))
        sel.append(sel_md("## 5. Unduh\nUnduh berkas `prod_p*_dialog.jsonl` dari `MyDrive/alicebrain_colab/produksi/` "
                          + ("ke `~/Projects/AliceBrain/data/colab_produksi/` (Linux).\n" if tahap6 else
                             "ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_produksi\\`.\n")))
        sel.append(sel_kode("!ls -la \"$KELUAR\"\n!wc -l \"$KELUAR\"/*_dialog.jsonl\n"))
    else:
        sel.append(sel_md("## 4. Jalankan tiap model (satu sel per model)\n"
                          "Pilot: 40 percakapan + 6x16 butir makna per model.\n"))
        for hf, nama in MODEL:
            sel.append(sel_kode("%%cd /content\n!python gen_colab.py --model %s --nama %s --keluar \"$KELUAR\" "
                                "--n-dialog 40 --n-makna 6 --seed 1\n" % (hf, nama)))
        sel.append(sel_md("## 5. Selesai\nUnduh folder `MyDrive/alicebrain_colab/pilot/` (klik kanan -> Download) "
                          "lalu taruh isinya di `D:\\Project Pribadi\\AliceBrain\\data\\colab_pilot\\`.\n"))
        sel.append(sel_kode("!ls -la \"$KELUAR\"\n!cat \"$KELUAR\"/*_stat.json\n"))

    nb = {"cells": sel, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    keluar = (KELUAR.replace("pilot", "ragam") if ragam else KELUAR.replace("pilot", "fakta") if fakta else KELUAR.replace("pilot", "sft") if sft
              else KELUAR.replace("pilot", "produksi6") if tahap6
              else KELUAR.replace("pilot", "produksi5") if tahap5
              else KELUAR.replace("pilot", "produksi4") if tahap4
              else KELUAR.replace("pilot", "produksi3") if tahap3
              else KELUAR.replace("pilot", "produksi2") if tahap2
              else KELUAR.replace("pilot", "produksi") if produksi else KELUAR)
    json.dump(nb, io.open(keluar, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("notebook: %s | benih dialog %d, makna %d, topik %d" % (keluar, len(dialog), len(makna), len(topik)))


# Produksi: pemenang pilot buta 27 Sep (Sahabat-AI, dialog 96/100)
MODEL_PRODUKSI = "GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct"
N_POTONGAN = 10
N_POTONGAN_SFT = 5
N_POTONGAN2 = 10      # produksi tahap 2: potongan 11-20
N_POTONGAN3 = 7       # produksi tahap 3 (cakupan luas): potongan 21-27, ~41 CU dari ~48 sisa
N_POTONGAN4 = 9       # produksi tahap 4 (data unik d232): potongan 28-36, ~52 CU dari 60 sisa
N_POTONGAN5 = 24      # produksi tahap 5 (data unik d464): potongan 37-60; jalankan sebanyak CU cukup
N_POTONGAN6 = 70      # produksi tahap 6 (data unik L4 d520, 22 Des 2026): potongan 61-130; ~23 dulu (CU yg akan hangus)
# Pilot ragam (19 Nov 2026): generator dari keluarga model dasar BERBEDA + kerangka prompt baru, lawan kontrol Sahabat-AI
# (resep produksi tahap 5 persis). Sahabat-AI Llama3 terverifikasi di HF; Gemma 3 & Qwen3 dari ingatan + pencarian.
LENGAN_RAGAM = [
    ("GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct", "ragam_kontrol", "",
     "KONTROL: Sahabat-AI Gemma2 9B, prompt lama (resep produksi tahap 5 persis). Pembanding kebaruan."),
    ("GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct", "ragam_gaya", "--gaya 1",
     "Sahabat-AI Gemma2 9B dengan KERANGKA PROMPT BARU (penutur, jenis obrolan, gaya bahasa, panjang giliran bervariasi)."),
    ("GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct", "ragam_llama", "",
     "Sahabat-AI Llama3 8B (model dasar Llama 3), prompt lama. Model berpagar: setujui lisensinya di halaman HF dulu."),
    ("google/gemma-3-12b-it", "ragam_gemma3", "--tanpa-gambar 1",
     "Gemma 3 12B-it, prompt lama. Model berpagar: setujui lisensinya di HF dulu. Kalau galat soal `limit_mm_per_prompt`, "
     "hapus `--tanpa-gambar 1` dan jalankan ulang."),
    ("Qwen/Qwen3-14B", "ragam_qwen3", "--no-think 1",
     "Qwen3 14B, mode berpikir DIMATIKAN, prompt lama. Huruf non-Latin otomatis dibuang oleh saringan."),
]
JUDUL_RAGAM = ("# AliceBrain -- PILOT RAGAM DATA (5 lengan)\n\n"
               "v38: data unik tambahan dari generator & prompt yang SAMA tidak menolong. Pilot ini mencari sumber yang "
               "GAYANYA berbeda: 3 generator dari keluarga model lain + 1 kerangka prompt baru, lawan kontrol Sahabat-AI. "
               "Runtime: **L4 GPU**. Sel 1-3 sekali per sesi; lalu satu sel lengan per kali. Perkiraan total ~5-7 CU. "
               "Berkas ke `MyDrive/alicebrain_colab/ragam/`. Terputus? Jalankan ulang sel lengan itu -- melanjutkan.\n")
MODE = "pilot"

if __name__ == "__main__":
    import sys
    MODE = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    assert MODE in ("pilot", "produksi", "produksi2", "produksi3", "produksi4", "produksi5", "produksi6", "sft", "fakta", "ragam"), MODE
    main()
