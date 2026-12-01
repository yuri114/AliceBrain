"""Menghasilkan pasangan dialog Indonesia dengan model lokal -- DUA ARM, terkontrol.

KENAPA ADA
----------
XPersona memberi 5,2 token/parameter untuk model 1.264.976 parameter; Chinchilla
menyarankan 20. Model KEKURANGAN DATA, dan menaikkan parameter justru memperburuk
rasionya. Tidak ada korpus dialog Indonesia yang cukup besar, jadi pilihannya MEMBUAT.

Uji awal (`uji_hasilkan_dialog.py`) menemukan model lokal sanggup menulis dialog dua orang
pada 72,7 token/detik -- cukup cepat -- TAPI mengulang template:

    A: Makanan favoritku adalah makanan pedas.
    B: Makanan favoritku adalah sushi.

Keragaman adalah tuas yang paling konsisten bertahan di proyek ini. Korpus besar yang
seragam tidak akan menolong.

Batch tulisan Claude (`data/dialog_claude_batch1.txt`, 143 pasangan) diukur 29% lebih
beragam secara leksikal daripada XPersona pada ukuran yang sama (TTR 0,553 lawan 0,429),
dengan kueri 100% unik. Pertanyaan berkas ini: APAKAH KERAGAMAN ITU BISA DIPINDAHKAN ke
model lokal lewat contoh few-shot.

RANCANGAN TERKONTROL -- kenapa ada dua arm
-------------------------------------------
Menjalankan versi few-shot saja lalu membandingkannya dengan angka uji lama TIDAK SAH:
promptnya berbeda, topiknya berbeda, jumlahnya berbeda. Maka dua arm dijalankan di sini:

    kontrol : prompt + topik, TANPA contoh
    fewshot : prompt + topik yang SAMA + 10 contoh dari batch Claude

Topik, seed, jumlah panggilan, dan batas token IDENTIK. Satu-satunya yang berbeda ada
tidaknya contoh -- jadi selisih TTR-nya bisa diatribusikan.

Contoh few-shot DIPUTAR: tiap panggilan mengambil 10 pasangan acak dari 143 yang ada,
supaya modelnya tidak menyalin satu himpunan contoh yang sama berulang-ulang.

SEED PER BATCH -- WAJIB BERBEDA
------------------------------
Versi pertama memakai seed TETAP (topik 4242, rotasi contoh 777, model 99). Itu aman untuk
satu run, tapi menjalankannya berkali-kali akan memilih URUTAN TOPIK DAN CONTOH YANG SAMA
setiap kali -- 12 batch akan jadi 12 salinan yang nyaris identik. Cacat itu tidak terlihat
di run tunggal panjang, dan baru terekspos begitu pekerjaannya dipecah jadi batch.
Sekarang seed jadi argumen, dan tiap batch WAJIB memakai angka berbeda.

DEDUP LINTAS BATCH
------------------
Set `unik` hanya berlaku dalam satu proses. Lintas batch, pasangan yang sama bisa muncul
lagi -- dan duplikat adalah kebalikan dari keragaman, satu-satunya tuas yang terbukti di
proyek ini. Maka semua berkas `data/gen_b*.txt` yang sudah ada dibaca lebih dulu dan
isinya dipakai sebagai daftar larangan.

Pakai: python hasilkan_dialog.py <kontrol|fewshot> <n_panggilan> <keluaran> <seed>
"""
import glob
import io
import os
import random
import re
import sys
import time

MODEL = "../Project Alice/Model/alice-v2026.08.gguf"
# Kolam benih GABUNGAN, bukan satu batch. Batch 1 pendek-pendek (median 7 kata), batch 2
# sengaja ditulis lebih panjang dan lebih formal (median 11 kata); irisan kosakatanya cuma
# 17%, jadi keduanya melengkapi, bukan mengulang. Contoh few-shot diputar 10 per panggilan,
# dan kolam yang lebih beragam berarti pola yang ditiru model juga lebih beragam.
CONTOH = "data/benih_claude.txt"

# Topik sengaja dari kehidupan sehari-hari Indonesia, bukan daftar abstrak -- korpus
# XPersona terasa "terjemahan" sebagian karena topiknya khas Amerika (homecoming queen,
# yacht, Nintendo). Topik di sini tidak menjamin hasilnya bagus, tapi ia MENYEBARKAN
# cakupan, dan penyebaran itu yang diukur lewat TTR.
TOPIK = [
    "pekerjaan dan lembur", "makanan dan warung langganan", "keluarga dan anak",
    "transportasi dan macet", "cuaca dan musim hujan", "kesehatan dan berobat",
    "tetangga dan lingkungan", "sekolah dan biaya", "uang dan akhir bulan",
    "hobi di waktu luang", "kampung halaman dan mudik", "hewan peliharaan",
    "belanja dan harga naik", "olahraga dan kebugaran", "listrik dan air di rumah",
    "handphone dan internet", "pernikahan dan acara keluarga", "pasar dan tawar-menawar",
    "kos dan pindahan", "ibadah dan hari besar", "kendaraan dan bengkel",
    "pekerjaan rumah dan bersih-bersih", "teman lama dan reuni", "rencana akhir pekan",
    "antrian dan urusan administrasi", "kebisingan dan tidur", "masak dan resep",
    "tanaman dan kebun", "perbaikan rumah", "kabar buruk dan menghibur",
]

# SUDUT PERCAKAPAN -- dimensi KEDUA, ditambahkan 18 Sep 2026.
#
# Dengan topik saja, model selalu memberi pertanyaan paling umum untuk topik itu:
# "Kamu suka olahraga apa?" muncul 46 kali, "Kamu suka warna apa?" 40 kali, dan 10,2%
# pasangan terlibat kueri berulang. Kolam pertanyaannya jenuh jauh sebelum korpus cukup
# besar -- proyeksi di 21 batch cuma ~72% kueri unik.
#
# 30 topik x 16 sudut = 480 kombinasi, dan sudutnya memaksa pertanyaan SITUASIONAL
# ("Kenapa tagihannya naik bulan ini?") bukan pertanyaan preferensi ("Kamu suka apa?").
# DIMENSI SUDUT DIMATIKAN 19 Sep 2026 -- DUA KALI DIUJI, DUA KALI GAGAL.
#
# Uji buta (n=80 tiap kali, pembanding dinilai di sesi yang SAMA supaya pergeseran
# penilaianku sendiri tidak ikut terhitung):
#
#     batch 3 sudut EMOSIONAL : 75,0%  lawan batch 1 tanpa sudut 85,0%   (-10,0)
#     batch 4 sudut FAKTUAL   : 75,0%  lawan batch 1 tanpa sudut 92,5%   (-17,5, p=0,034)
#
# Batch 4 dibuat untuk menguji dugaan bahwa sudut EMOSIONAL memanggil mode persona model.
# Dugaan itu SALAH: membuang seluruh muatan emosi memberi angka yang sama persis, 75,0%.
# Yang merusak dimensi sudutnya SENDIRI -- prompt yang lebih panjang dan lebih menuntut
# membuat model kehilangan koherensi, terlepas dari isi sudutnya.
#
# Yang membuat ini bisa dibuang tanpa kehilangan apa-apa: masalah FATAL yang memicu
# seluruh percobaan sudut -- kueri berulang dengan jawaban "benar" berbeda-beda -- sudah
# diselesaikan DEDUP BERBASIS KUERI, bukan oleh sudut. Sudut cuma menaikkan hasil per
# batch, dan itu tidak sebanding dengan 17,5 poin koherensi.
#
# Ongkosnya: tanpa sudut, lebih banyak pasangan ditolak dedup seiring kolam membesar,
# jadi hasil per batch menurun. Itu pertukaran yang disengaja.
PAKAI_SUDUT = False

SUDUT = [
    # HANYA SUDUT FAKTUAL -- direvisi 19 Sep 2026 sesudah batch 3 diukur.
    #
    # Versi pertama mencampur sudut emosional (mengeluh, khawatir, menyalahkan, memuji,
    # bercanda, kabar buruk, mengingat masa lalu, membantah) dengan yang faktual. Hasilnya
    # pertukaran, bukan perbaikan:
    #
    #     pertanyaan generik   9,7% -> 2,6%   (membaik)
    #     kueri berulang      46x   -> 1x     (membaik)
    #     koherensi buta      85,0% -> 75,0%  (memburuk, p=0,264)
    #     TTR                 0,483 -> 0,419  (memburuk)
    #     tag persona bocor    1,27% -> 4,06% (memburuk)
    #
    # DUGAAN yang diuji di sini: sudut EMOSIONAL memanggil mode persona `alice-v2026.08`
    # (model ini sudah pernah gagal jadi hakim karena selalu menjawab dalam karakter), dan
    # lonjakan tag [sarkastik]/[lembut] yang searah mendukungnya. Kalau benar, membuang
    # sudut emosional akan memulihkan koherensi TANPA mengembalikan kueri berulang.
    #
    # Kalau koherensi TIDAK pulih, dugaannya salah dan penyebabnya dimensi sudut itu
    # sendiri -- bukan muatan emosinya. Itu jawaban yang berbeda dan mengarah ke opsi A.
    "seseorang minta saran", "seseorang menawar harga",
    "dua orang merencanakan sesuatu", "seseorang membandingkan dua pilihan",
    "seseorang menjelaskan sebab sesuatu", "seseorang minta tolong",
    "seseorang menanyakan sesuatu yang teknis", "seseorang menanyakan harga dan biaya",
    "seseorang menanyakan cara melakukan sesuatu", "seseorang menanyakan jadwal dan waktu",
    "seseorang menanyakan lokasi atau arah", "seseorang melaporkan sesuatu yang rusak",
    "seseorang menanyakan syarat atau aturan", "seseorang memberi instruksi",
    "seseorang mengoreksi informasi yang keliru",
]


def baca_contoh(path):
    pisah = chr(10) + chr(10)
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split(pisah):
        x = [t for t in b.strip().split(chr(10)) if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def urai(teks):
    """Ambil pasangan >> / << dari keluaran model. Baris cacat DILEWATI, tidak ditebak."""
    out = []
    baris = [b.strip() for b in teks.split(chr(10))]
    i = 0
    while i < len(baris) - 1:
        if baris[i].startswith(">> ") and baris[i + 1].startswith("<< "):
            q = baris[i][3:].strip()
            a = baris[i + 1][3:].strip()
            # Buang yang terlalu pendek/panjang: terlalu pendek tidak membawa makna,
            # terlalu panjang biasanya tanda model kehilangan format.
            if 3 <= len(q) <= 120 and 3 <= len(a) <= 120:
                out.append((q, a))
            i += 2
        else:
            i += 1
    return out


def main():
    if len(sys.argv) < 5:
        print("Pakai: python hasilkan_dialog.py <kontrol|fewshot> <n_panggilan> "
              "<keluaran> <seed>")
        return
    arm = sys.argv[1]
    n_panggilan = int(sys.argv[2])
    keluar = sys.argv[3]
    seed = int(sys.argv[4])
    assert arm in ("kontrol", "fewshot"), "arm harus kontrol atau fewshot"

    contoh = baca_contoh(CONTOH)
    print("contoh tersedia: %d pasangan | seed batch: %d" % (len(contoh), seed))

    # DAFTAR LARANGAN dari batch-batch sebelumnya -- lihat catatan di kepala berkas.
    # DEDUP BERBASIS KUERI, bukan pasangan utuh.
    #
    # Versi pertama melarang pasangan (kueri, jawaban) yang persis sama. Itu TIDAK CUKUP,
    # dan diukur setelah dua batch: "Kamu suka olahraga apa?" muncul 46 kali dengan 46
    # jawaban "benar" yang berbeda; 10,2% pasangan terlibat kueri berulang.
    #
    # Kenapa fatal untuk tugas ini: korpus diubah jadi blok 3-kandidat dengan pengecoh
    # diambil acak dari kolam jawaban. Kalau kueri yang sama punya banyak jawaban "benar",
    # jawaban A akan jadi LABEL di satu blok dan PENGECOH di blok lain dengan kueri yang
    # SAMA PERSIS. Itu bukan derau acak, itu supervisi yang saling bertentangan.
    #
    # Maka yang dilarang KUERINYA: satu kueri hanya boleh punya satu jawaban di korpus.
    larang = set()
    for f in sorted(glob.glob("data/gen_b*.txt")):
        if os.path.abspath(f) == os.path.abspath(keluar):
            continue
        larang.update(q for q, _ in baca_contoh(f))
    if larang:
        print("dedup: %d kueri dari batch sebelumnya jadi daftar larangan" % len(larang))

    from llama_cpp import Llama
    print("memuat model ...", flush=True)
    llm = Llama(model_path=MODEL, n_ctx=2048, n_gpu_layers=-1, verbose=False, seed=seed)

    # Seed sama untuk kedua ARM pada batch yang sama -> topiknya identik, jadi selisih
    # antar-arm bukan karena topik. Antar BATCH seed-nya berbeda; lihat kepala berkas.
    rnd = random.Random(4242 + seed)
    rnd_contoh = random.Random(777 + seed)

    t0 = time.time()
    total = 0
    unik = set()
    with io.open(keluar, "w", encoding="utf-8") as f:
        for i in range(n_panggilan):
            topik = rnd.choice(TOPIK)
            sudut = rnd.choice(SUDUT) if PAKAI_SUDUT else ""
            if PAKAI_SUDUT:
                kepala = ("Tulis 8 pasangan tanya-jawab percakapan sehari-hari bahasa "
                          "Indonesia tentang " + topik + ", dalam situasi " + sudut + ". "
                          "Pertanyaannya harus SPESIFIK dan berbeda-beda, bukan pertanyaan "
                          "umum seperti 'Kamu suka apa?'. Jawaban harus benar-benar "
                          "menanggapi pertanyaannya. Gunakan format:"
                          "\n>> pertanyaan\n<< jawaban\n\n")
            else:
                # Prompt batch 1-2, yang terukur paling koheren (85,0% dan 92,5%).
                kepala = ("Tulis 8 pasangan tanya-jawab percakapan sehari-hari bahasa "
                          "Indonesia tentang " + topik + ". Jawaban harus benar-benar "
                          "menanggapi pertanyaannya. Gunakan format:"
                          "\n>> pertanyaan\n<< jawaban\n\n")
            if arm == "fewshot":
                c = rnd_contoh.sample(contoh, 10)
                kepala += "Contoh:\n"
                for q, a in c:
                    kepala += ">> " + q + chr(10) + "<< " + a + chr(10) + chr(10)
                kepala += ("Sekarang tulis 8 pasangan baru tentang " + topik +
                           (", situasi " + sudut if PAKAI_SUDUT else "") + ":\n")
            r = llm(kepala, max_tokens=400, temperature=0.95, top_p=0.95,
                    stop=["\n\n\n", "Contoh:"])
            ps = urai(r["choices"][0]["text"])
            for q, a in ps:
                if q in unik or q in larang:
                    continue
                unik.add(q)
                f.write(">> " + q + chr(10) + "<< " + a + chr(10) + chr(10))
                total += 1
            if (i + 1) % 25 == 0:
                dtk = time.time() - t0
                print("    %d/%d panggilan | %d pasangan | %.0f dtk | %.1f pasangan/dtk"
                      % (i + 1, n_panggilan, total, dtk, total / max(1e-9, dtk)), flush=True)

    dtk = time.time() - t0
    print("SELESAI arm=%s: %d pasangan dalam %.0f detik (%.1f pasangan/detik, %.0f/jam)"
          % (arm, total, dtk, total / max(1e-9, dtk), 3600 * total / max(1e-9, dtk)))
    print("keluaran: %s" % keluar)


if __name__ == "__main__":
    main()
