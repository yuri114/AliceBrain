"""UJI BICARA: apakah model bisa BERBICARA -- menulis balasan yang NYAMBUNG dan WAJAR?

KENAPA ADA
----------
Garis finis tahap bahasa (disepakati 25 Sep 2026) adalah model yang BISA BERBICARA, bukan
skor uji struktur atau akurasi memilih balasan -- itu alat diagnosis, bukan tujuannya.

Titik awal yang sudah tercatat (HASIL_EKSPERIMEN.md bagian 4): model `alicebrain`
    "aku capek banget hari ini" -> "[ngobrol][lembut] Progress kamu seneng sih, kamu"
"Menguasai musiknya, bukan liriknya": bentuknya sudah ada, isinya tidak nyambung. Jadi dari
dua kriteria di sini, NYAMBUNG-lah yang menentukan garis finis.

Semua kerja makna sejak 18 Sep melatih ENCODER (pemilih balasan, 62,6%), sementara yang
berbicara adalah GENERATOR. Keduanya model terpisah; kemampuan memilih tidak otomatis masuk
ke generator. Lengan B dan D menyatukannya tanpa training: generator menulis 8 calon,
encoder memilih yang paling nyambung.

LENGAN (ditetapkan SEBELUM melihat hasil)
-----------------------------------------
    A  generator dialog (uji_pretrain_t64_e4, ppl 17,4), calon PERTAMA
    B  generator dialog, 8 calon, dipilih encoder terbaik (t64e4_DEVPILIH_ep3)
    C  generator cerita (uji_pretrain_cerita, ppl 19,6), calon PERTAMA
    D  generator cerita, 8 calon, dipilih encoder yang sama
    E  balasan MANUSIA asli -- penanda kalibrasi: kalau E tidak dinilai tinggi, penilaiannya
       yang rusak, bukan modelnya
Perbandingan utama: B lawan A (pesan sama -> uji berpasangan McNemar pada "nyambung").

PESAN: 100 pesan acak (seed tetap) dari DEV. Ujian TIDAK disentuh; uji bicara final di ujian
dilakukan SEKALI di akhir tahap bahasa.

PENILAIAN BUTA: semua (pesan, balasan) diacak jadi satu lembar TANPA keterangan lengan;
pasangan identik digabung (dinilai sekali, dipetakan balik lewat kunci). Kunci disimpan di
berkas terpisah dan TIDAK dibuka sampai penilaian selesai.

FORMAT PROMPT: "pesan\\r\\n" -- sama dengan korpus pretraining (CRLF). Balasan = teks sesudah
prompt sampai baris baru pertama.

PAKAI
-----
    python uji_bicara.py siapkan         -> bangkitkan calon + berkas skor encoder
    python uji_bicara.py lembar          -> lembar penilaian buta + kunci
    python uji_bicara.py hasil <nilai>   -> buka kunci, hitung per lengan + uji berpasangan
"""
import io
import json
import os
import random
import re
import subprocess
import sys

DIR = os.path.join("data", "uji_bicara")
SUMBER = os.path.join("data", "dev_xpersona.txt")
VOCAB = os.path.join("data", "vocab_cerita.bpe")
GEN = {"dialog": "checkpoints/uji_pretrain_t64_e4.bin", "cerita": "checkpoints/uji_pretrain_cerita.bin"}
ENKODER = "checkpoints/model_semantik_t64e4_DEVPILIH_ep3"
N_PESAN, N_CALON, PANJANG = 100, 8, 40
SEED = 20260925


def baca_pasangan():
    out = []
    for b in io.open(SUMBER, encoding="utf-8").read().split("\n\n"):
        x = [t for t in b.split("\n") if t.strip()]
        if len(x) < 3 or not x[0].startswith(">> ") or not x[-1].startswith("<< "):
            continue
        kand = [t[2:].strip() for t in x[1:-1]]
        out.append((x[0][3:].strip(), kand[int(x[-1][3:]) - 1]))
    return out


# Generator dengan VOCAB DIALOG (29 Sep, audit): korpus dinormalkan ke LF dan vocab-nya dilatih di
# dialog, jadi prompt-nya WAJIB diakhiri "\n" (bukan "\r\n") dan dipasangkan dengan vocab_dialog.bpe.
# Salah pasang vocab -> generate.exe menolak (ukuran beda); salah baris baru -> diam-diam salah domain.
VOCAB_DIALOG = os.path.join("data", "vocab_dialog.bpe")
GEN_LF = {}   # ckpt -> vocab, diisi untuk generator ber-vocab dialog (lihat daftarkan_lf)


def daftarkan_lf(ckpt, vocab=VOCAB_DIALOG):
    GEN_LF[ckpt] = vocab


def bangkitkan(ckpt, pesan, suhu=None, top_p=None, seed=None):
    """Tanpa suhu/top_p = perilaku uji bicara v1 persis (sampel suhu 1 tanpa pemotongan).
    Dengan keduanya = nucleus sampling (generate.exe argumen 5-7, sejak 25 Sep)."""
    lf = ckpt in GEN_LF
    prompt = pesan + ("\n" if lf else "\r\n")
    # 27 Okt 2026: generate_ringan.exe (inferensi saja, bobot f32, cache K/V) -- keluaran TERBUKTI identik byte
    # demi byte dengan generate.exe (60/60 kasus d116/d232/d464, 40 & 130 token; logit f64 selisih 0,0), RAM ~6x
    # lebih kecil, 4-20x lebih cepat. generate.exe tetap ada sebagai acuan.
    arg = ["./generate_ringan.exe", prompt, str(PANJANG), ckpt, GEN_LF[ckpt] if lf else VOCAB]
    if suhu is not None:
        arg += [str(suhu), str(top_p if top_p is not None else 1.0)]
        if seed is not None:
            arg.append(str(seed))
    keluar = subprocess.run(arg, capture_output=True, text=True, encoding="utf-8",
                            errors="replace").stdout
    # Kepala berakhir dengan '(N token)' + baris kosong. JANGAN memotong per jumlah baris:
    # prompt berisi baris baru, jadi baris kepala 'Prompt: "..."' ikut terpecah (versi
    # pertama fungsi ini memotong di tempat yang salah dan mengembalikan '" (40 token)').
    penanda = "(%d token)\n\n" % PANJANG
    if penanda not in keluar:
        return ""
    teks = keluar.split(penanda, 1)[1]
    if teks.startswith(pesan):
        teks = teks[len(pesan):]
    teks = teks.lstrip("\r\n")
    return re.split(r"[\r\n]", teks, maxsplit=1)[0].strip()


# Pembangkitan PARALEL (1 Okt 2026). generate.exe menghitung ulang seluruh jendela tiap token di mesin
# CPU (tanpa cache) -- d464 ~3,8 dtk/balasan. Diukur: 1 proses OpenMP 20 thread 4,2 dtk; 2 proses x 20
# thread SALING MEMPERLAMBAT (rebutan inti); 4 proses x OMP_NUM_THREADS=5 = 2,56 dtk/balasan efektif (1,5x).
# Seed per panggilan tetap -> hasil IDENTIK dengan pemanggilan berurutan.
PEKERJA, THREAD_PER_PEKERJA = 4, "5"


def bangkitkan_banyak(tugas):
    """tugas = daftar (ckpt, pesan, suhu, top_p, seed) -> daftar balasan, urutan sama."""
    from concurrent.futures import ThreadPoolExecutor
    os.environ["OMP_NUM_THREADS"] = THREAD_PER_PEKERJA
    with ThreadPoolExecutor(PEKERJA) as ex:
        return list(ex.map(lambda t: bangkitkan(t[0], t[1], t[2], t[3], seed=t[4]), tugas))


def siapkan():
    os.makedirs(DIR, exist_ok=True)
    pasangan = baca_pasangan()
    pilih = random.Random(SEED).sample(range(len(pasangan)), N_PESAN)
    data = {"pesan": [pasangan[i][0] for i in pilih], "manusia": [pasangan[i][1] for i in pilih],
            "calon": {}}
    for nama, ckpt in GEN.items():
        semua = []
        for k, p in enumerate(data["pesan"]):
            semua.append([bangkitkan(ckpt, p) for _ in range(N_CALON)])
            if (k + 1) % 10 == 0:
                print("  %s: %d/%d pesan" % (nama, k + 1, N_PESAN), flush=True)
        data["calon"][nama] = semua
        # Berkas untuk encoder: satu blok per pesan, 8 calon. Calon KOSONG diganti "..."
        # supaya dump_cocok tidak melewati bloknya (ia diam-diam melewati blok tak lengkap
        # -> urutan bergeser -> skor menempel ke pesan yang salah).
        with io.open(os.path.join(DIR, "calon_%s.txt" % nama), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(data["pesan"], semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
    json.dump(data, io.open(os.path.join(DIR, "calon.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    kosong = {n: sum(1 for cs in data["calon"][n] for c in cs if not c) for n in GEN}
    print("selesai. calon kosong:", kosong)


def lembar():
    data = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    pilihan = {}
    for nama in GEN:
        skor = [float(x) for x in io.open(os.path.join(DIR, "skor_%s.txt" % nama)).read().split()]
        if len(skor) != N_PESAN * N_CALON:
            raise SystemExit("skor_%s: %d angka, harusnya %d" % (nama, len(skor), N_PESAN * N_CALON))
        pilihan[nama] = [max(range(N_CALON), key=lambda j: skor[i * N_CALON + j]) for i in range(N_PESAN)]

    lengan = {}
    for i in range(N_PESAN):
        lengan[("A", i)] = data["calon"]["dialog"][i][0]
        lengan[("B", i)] = data["calon"]["dialog"][i][pilihan["dialog"][i]]
        lengan[("C", i)] = data["calon"]["cerita"][i][0]
        lengan[("D", i)] = data["calon"]["cerita"][i][pilihan["cerita"][i]]
        lengan[("E", i)] = data["manusia"][i]

    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 1).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_nilai.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, data["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_JANGAN_DIBUKA.json"), "w"))
    print("lembar: %d butir unik (dari %d balasan) -> %s"
          % (len(urut), len(lengan), os.path.join(DIR, "lembar_nilai.tsv")))
    print("dipilih encoder = calon pertama: dialog %d/100, cerita %d/100"
          % (sum(1 for x in pilihan["dialog"] if x == 0), sum(1 for x in pilihan["cerita"] if x == 0)))


def hasil(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().strip().split("\n")[1:]:
        x = b.split("\t")
        nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in "ABCDE"}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for l, nama in zip("ABCDE", ["generator dialog", "dialog + encoder", "generator cerita",
                                 "cerita + encoder", "MANUSIA (kalibrasi)"]):
        v = list(per[l].values())
        print("  %s %-22s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama, 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B", "A"), ("D", "C"), ("C", "A")):
        a = sum(1 for i in per[x] if per[x][i][0] and not per[y][i][0])
        b = sum(1 for i in per[x] if per[y][i][0] and not per[x][i][0])
        print("  nyambung %s lawan %s: %d lawan %d, p = %.3g" % (x, y, a, b, binom_dua_sisi(a, b)))


# ---------------------------------------------------------------------------------------
# V2 (25 Sep): NUCLEUS SAMPLING. Pengaturan (suhu, top_p) dipilih LEBIH DULU oleh
# pilih_dekode.py di 200 pesan TERPISAH -- bukan di sini, supaya tidak ada kutukan-pemenang.
#
# Lengan:  A2 dialog + nucleus, calon pertama   B2 dialog + nucleus, 8 calon, encoder memilih
#          A, B = balasan v1 dicampur LAGI dan dinilai ulang buta -> jangkar PERGESERAN penilai
#                 antarsesi (dibandingkan dengan nilai v1-nya sendiri)
#          E = manusia (kalibrasi)
# Perbandingan utama: A2 lawan A (efek nucleus), B2 lawan B (efek nucleus bila encoder memilih).
# Seed tetap per calon -> pembangkitan bisa diulang persis.
def siapkan2(suhu, top_p):
    data = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    semua = []
    for k, p in enumerate(data["pesan"]):
        semua.append([bangkitkan(GEN["dialog"], p, suhu, top_p, seed=5000 + N_CALON * k + j)
                      for j in range(N_CALON)])
        if (k + 1) % 10 == 0:
            print("  v2: %d/%d pesan" % (k + 1, N_PESAN), flush=True)
    with io.open(os.path.join(DIR, "calon_v2.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(data["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    json.dump({"suhu": suhu, "top_p": top_p, "calon": semua},
              io.open(os.path.join(DIR, "calon_v2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("selesai. calon kosong: %d" % sum(1 for cs in semua for c in cs if not c))


def _pilih(path_skor):
    skor = [float(x) for x in io.open(path_skor).read().split()]
    if len(skor) != N_PESAN * N_CALON:
        raise SystemExit("%s: %d angka, harusnya %d" % (path_skor, len(skor), N_PESAN * N_CALON))
    return [max(range(N_CALON), key=lambda j: skor[i * N_CALON + j]) for i in range(N_PESAN)]


def lembar2():
    v1 = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    v2 = json.load(io.open(os.path.join(DIR, "calon_v2.json"), encoding="utf-8"))
    p1, p2 = _pilih(os.path.join(DIR, "skor_dialog.txt")), _pilih(os.path.join(DIR, "skor_v2.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("A2", i)] = v2["calon"][i][0]
        lengan[("B2", i)] = v2["calon"][i][p2[i]]
        lengan[("A", i)] = v1["calon"]["dialog"][i][0]
        lengan[("B", i)] = v1["calon"]["dialog"][i][p1[i]]
        lengan[("E", i)] = v1["manusia"][i]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 2).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v2.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v1["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v2_JANGAN_DIBUKA.json"), "w"))
    print("lembar v2: %d butir unik (dari %d balasan), pengaturan suhu=%s top_p=%s"
          % (len(urut), len(lengan), v2["suhu"], v2["top_p"]))


def hasil2(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v2_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("A2", "B2", "A", "B", "E")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A2": "dialog + nucleus", "B2": "dialog + nucleus + encoder", "A": "v1 dialog (jangkar)",
            "B": "v1 dialog + encoder (jangkar)", "E": "MANUSIA (kalibrasi)"}
    for l in ("A2", "B2", "A", "B", "E"):
        v = list(per[l].values())
        print("  %-3s %-30s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A2", "A"), ("B2", "B"), ("B2", "A2")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-3s lawan %-2s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))
    return per


# V3 (27 Sep): encoder KORPUS MAKNA (model_semantik_makna_ep2, dipilih dev) memilih dari 8 calon
# v2 yang PERSIS SAMA -- satu-satunya beda dengan B2 adalah encoder-nya. Skor lama direproduksi
# dulu (selisih 0,0). Encoder baru memilih calon lain di 25/100 pesan -> uji hanya ditentukan
# 25 pesan itu (daya terbatas, diketahui SEBELUM menilai).
# Lengan: B3 encoder makna | B2 encoder lama (dinilai ulang = jangkar pergeseran) | E manusia.
# Perbandingan utama (ditetapkan sebelumnya): NYAMBUNG B3 lawan B2, berpasangan.
def lembar3():
    v1 = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    v2 = json.load(io.open(os.path.join(DIR, "calon_v2.json"), encoding="utf-8"))
    p2 = _pilih(os.path.join(DIR, "skor_v2.txt"))
    p3 = _pilih(os.path.join(DIR, "skor_v3_makna.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("B3", i)] = v2["calon"][i][p3[i]]
        lengan[("B2", i)] = v2["calon"][i][p2[i]]
        lengan[("E", i)] = v1["manusia"][i]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 3).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v3.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v1["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v3_JANGAN_DIBUKA.json"), "w"))
    print("lembar v3: %d butir unik (dari %d balasan); B3 beda dari B2 di %d pesan"
          % (len(urut), len(lengan), sum(1 for i in range(N_PESAN) if p2[i] != p3[i])))


def hasil3(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v3_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("B3", "B2", "E")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"B3": "nucleus + encoder MAKNA", "B2": "nucleus + encoder lama (jangkar)",
            "E": "MANUSIA (kalibrasi)"}
    for l in ("B3", "B2", "E"):
        v = list(per[l].values())
        print("  %-3s %-34s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for j, kr in ((0, "nyambung"), (1, "wajar")):
        a = sum(1 for i in per["B3"] if per["B3"][i][j] and not per["B2"][i][j])
        b = sum(1 for i in per["B3"] if per["B2"][i][j] and not per["B3"][i][j])
        print("  %-8s B3 lawan B2: %d lawan %d, p = %.3g" % (kr, a, b, binom_dua_sisi(a, b)))


# V4 (28 Sep): GENERATOR BARU uji_pretrain_colab (korpus dialog Colab/Sahabat-AI 23,2 jt token
# = 18,3 tok/param, lawan 5,45 jt = 4,3 tok/param). Resep, nucleus (0,7/0,8), SEED per calon
# (5000 + 8k + j), pesan, dan encoder PEMILIH (62,6%) SAMA PERSIS dengan v2 -- satu-satunya beda
# adalah korpus pretraining generatornya.
# Lengan: A4 generator baru calon pertama | B4 generator baru + encoder
#         A2, B2 = v2 (dinilai ULANG di lembar sama = jangkar & pembanding) | E manusia.
# Perbandingan UTAMA (ditetapkan sebelumnya): NYAMBUNG B4 lawan B2, berpasangan.
# Sekunder: A4 lawan A2 (efek generator tanpa encoder), wajar B4 lawan B2.
# Diketahui SEBELUM menilai: ppl val generator baru 22,2 lawan 17,4 -- val bergaya korpus lama.
GEN_V4 = "checkpoints/uji_pretrain_colab.bin"


def siapkan4():
    v2 = json.load(io.open(os.path.join(DIR, "calon_v2.json"), encoding="utf-8"))
    data = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    semua = []
    for k, p in enumerate(data["pesan"]):
        semua.append([bangkitkan(GEN_V4, p, v2["suhu"], v2["top_p"], seed=5000 + N_CALON * k + j)
                      for j in range(N_CALON)])
        if (k + 1) % 10 == 0:
            print("  v4: %d/%d pesan" % (k + 1, N_PESAN), flush=True)
    with io.open(os.path.join(DIR, "calon_v4.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(data["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    json.dump({"suhu": v2["suhu"], "top_p": v2["top_p"], "generator": GEN_V4, "calon": semua},
              io.open(os.path.join(DIR, "calon_v4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("selesai. calon kosong: %d" % sum(1 for cs in semua for c in cs if not c))


def lembar4():
    v1 = json.load(io.open(os.path.join(DIR, "calon.json"), encoding="utf-8"))
    v2 = json.load(io.open(os.path.join(DIR, "calon_v2.json"), encoding="utf-8"))
    v4 = json.load(io.open(os.path.join(DIR, "calon_v4.json"), encoding="utf-8"))
    p2, p4 = _pilih(os.path.join(DIR, "skor_v2.txt")), _pilih(os.path.join(DIR, "skor_v4.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("A4", i)] = v4["calon"][i][0]
        lengan[("B4", i)] = v4["calon"][i][p4[i]]
        lengan[("A2", i)] = v2["calon"][i][0]
        lengan[("B2", i)] = v2["calon"][i][p2[i]]
        lengan[("E", i)] = v1["manusia"][i]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 4).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v4.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v1["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v4_JANGAN_DIBUKA.json"), "w"))
    print("lembar v4: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil4(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v4_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("A4", "B4", "A2", "B2", "E")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A4": "generator BARU, calon pertama", "B4": "generator BARU + encoder",
            "A2": "generator lama, calon pertama", "B2": "generator lama + encoder", "E": "MANUSIA"}
    for l in ("A4", "B4", "A2", "B2", "E"):
        v = list(per[l].values())
        print("  %-3s %-32s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B4", "B2"), ("A4", "A2"), ("B4", "A4")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-3s lawan %-2s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V5 (28 Sep): PENGGARIS KEDUA -- pesan gaya OBROLAN ALAMI ke Alice (data/uji_bicara/pesan_v5.txt,
# 100 pesan ditulis Claude, 0 sama persis dgn korpus latih/benih). Alasan: v4 NEGATIF (B4 11% lawan
# B2 24%, p=0,011) tapi pesannya XPersona terjemahan; v5 menanyakan hal LAIN -- mana generator yang
# lebih baik untuk gaya bicara yang akan dipakai Alice. v4 TETAP hasil utama yang tercatat.
# BIAS DIKETAHUI SEBELUMNYA: penulis pesan = Claude, gaya mirip benih few-shot data Colab ->
# menguntungkan generator BARU. Tafsir: menang tipis di v5 TIDAK cukup; kalah di v5 = vonis kuat.
# Tanpa balasan manusia (pesan ditulis tanpa jawaban). Nucleus 0,7/0,8, 8 calon, encoder 62,6%.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG B5 generator baru lawan generator lama.
def siapkan5():
    pesan = [l.strip() for l in io.open(os.path.join(DIR, "pesan_v5.txt"), encoding="utf-8") if l.strip()]
    assert len(pesan) == N_PESAN
    out = {"pesan": pesan, "suhu": 0.7, "top_p": 0.8, "calon": {}}
    for nama, ck in (("baru", GEN_V4), ("lama", GEN["dialog"])):
        assert os.path.exists(ck), ck                 # path salah -> generate.exe diam2 kosong (v4)
        semua = []
        for k, p in enumerate(pesan):
            semua.append([bangkitkan(ck, p, 0.7, 0.8, seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
            if (k + 1) % 20 == 0:
                print("  v5 %s: %d/%d" % (nama, k + 1, N_PESAN), flush=True)
        out["calon"][nama] = semua
        with io.open(os.path.join(DIR, "calon_v5_%s.txt" % nama), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(pesan, semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
        print("  %s: calon kosong %d" % (nama, sum(1 for cs in semua for c in cs if not c)))
    json.dump(out, io.open(os.path.join(DIR, "calon_v5.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar5():
    v5 = json.load(io.open(os.path.join(DIR, "calon_v5.json"), encoding="utf-8"))
    pb = _pilih(os.path.join(DIR, "skor_v5_baru.txt"))
    pl = _pilih(os.path.join(DIR, "skor_v5_lama.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("A5b", i)] = v5["calon"]["baru"][i][0]
        lengan[("B5b", i)] = v5["calon"]["baru"][i][pb[i]]
        lengan[("A5l", i)] = v5["calon"]["lama"][i][0]
        lengan[("B5l", i)] = v5["calon"]["lama"][i][pl[i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 5).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v5.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v5["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v5_JANGAN_DIBUKA.json"), "w"))
    print("lembar v5: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil5(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v5_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("A5b", "B5b", "A5l", "B5l")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A5b": "generator BARU, calon pertama", "B5b": "generator BARU + encoder",
            "A5l": "generator lama, calon pertama", "B5l": "generator lama + encoder"}
    for l in ("A5b", "B5b", "A5l", "B5l"):
        v = list(per[l].values())
        print("  %-4s %-32s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B5b", "B5l"), ("A5b", "A5l")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V6 (29 Sep): GENERATOR VOCAB DIALOG (uji_pretrain_vocabdialog: vocab_dialog.bpe, korpus LF,
# offset_acak; val bpb 1,282 lawan 1,335 generator Colab, -4,0%). Pesan v5 yang SAMA, seed per calon
# SAMA (7000 + 8k + j), nucleus 0,7/0,8, encoder pemilih SAMA. Calon generator Colab dipakai ulang
# dari v5 (calon_v5.json "baru") dan DINILAI ULANG di lembar ini (pergeseran penilai).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG B6 lawan B5b. Hipotesis tambahan yang disebut
# sebelumnya: WAJAR naik (kata santai kini token utuh) -- diuji B6 lawan B5b juga.
GEN_V6 = "checkpoints/uji_pretrain_vocabdialog.bin"


def siapkan6():
    daftarkan_lf(GEN_V6)
    v5 = json.load(io.open(os.path.join(DIR, "calon_v5.json"), encoding="utf-8"))
    assert os.path.exists(GEN_V6) and os.path.exists(VOCAB_DIALOG)
    semua = []
    for k, p in enumerate(v5["pesan"]):
        semua.append([bangkitkan(GEN_V6, p, 0.7, 0.8, seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
        if (k + 1) % 20 == 0:
            print("  v6: %d/%d" % (k + 1, N_PESAN), flush=True)
    with io.open(os.path.join(DIR, "calon_v6.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v5["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    json.dump({"pesan": v5["pesan"], "generator": GEN_V6, "calon": semua},
              io.open(os.path.join(DIR, "calon_v6.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("selesai. calon kosong: %d" % sum(1 for cs in semua for c in cs if not c))


def lembar6():
    v5 = json.load(io.open(os.path.join(DIR, "calon_v5.json"), encoding="utf-8"))
    v6 = json.load(io.open(os.path.join(DIR, "calon_v6.json"), encoding="utf-8"))
    p5 = _pilih(os.path.join(DIR, "skor_v5_baru.txt"))
    p6 = _pilih(os.path.join(DIR, "skor_v6.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("A6", i)] = v6["calon"][i][0]
        lengan[("B6", i)] = v6["calon"][i][p6[i]]
        lengan[("A5b", i)] = v5["calon"]["baru"][i][0]
        lengan[("B5b", i)] = v5["calon"]["baru"][i][p5[i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 6).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v6.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v5["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v6_JANGAN_DIBUKA.json"), "w"))
    print("lembar v6: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil6(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v6_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("A6", "B6", "A5b", "B5b")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A6": "vocab DIALOG, calon pertama", "B6": "vocab DIALOG + encoder",
            "A5b": "Colab vocab lama, calon pertama", "B5b": "Colab vocab lama + encoder"}
    for l in ("A6", "B6", "A5b", "B5b"):
        v = list(per[l].values())
        print("  %-4s %-32s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B6", "B5b"), ("A6", "A5b")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V7 (29 Sep): KEDUA generator dengan pengaturan nucleus TERKALIBRASI masing-masing (pilih_dekode2.py,
# 150 pesan dev terpisah, aturan tetap kata_sah tertinggi | distinct2 >= 0,5, kosong <= 5%):
#     Colab vocab lama   suhu 0,5 top_p 0,8
#     vocab DIALOG       suhu 0,5 top_p 0,9
# Pesan v5 yang sama, seed per calon 7000 + 8k + j, 8 calon, encoder pemilih sama. Semua calon DIBANGKITKAN
# ULANG (pengaturan berubah) dan dinilai di SATU lembar.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG B7d lawan B7c. WAJAR dilaporkan berdampingan --
# v6 menunjukkan vocab dialog kalah wajar; v7 menguji apakah itu karena pengaturan nucleus.
PENGATURAN_V7 = {"c": (GEN_V4, 0.5, 0.8), "d": (GEN_V6, 0.5, 0.9)}


def siapkan7():
    daftarkan_lf(GEN_V6)
    v5 = json.load(io.open(os.path.join(DIR, "calon_v5.json"), encoding="utf-8"))
    out = {"pesan": v5["pesan"], "pengaturan": {k: list(v) for k, v in PENGATURAN_V7.items()}, "calon": {}}
    for kode, (ck, suhu, top_p) in PENGATURAN_V7.items():
        semua = []
        for k, p in enumerate(v5["pesan"]):
            semua.append([bangkitkan(ck, p, suhu, top_p, seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
            if (k + 1) % 25 == 0:
                print("  v7 %s: %d/%d" % (kode, k + 1, N_PESAN), flush=True)
        out["calon"][kode] = semua
        with io.open(os.path.join(DIR, "calon_v7_%s.txt" % kode), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(v5["pesan"], semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
        print("  %s: calon kosong %d" % (kode, sum(1 for cs in semua for c in cs if not c)))
    json.dump(out, io.open(os.path.join(DIR, "calon_v7.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar7():
    v7 = json.load(io.open(os.path.join(DIR, "calon_v7.json"), encoding="utf-8"))
    pc = _pilih(os.path.join(DIR, "skor_v7_c.txt"))
    pd = _pilih(os.path.join(DIR, "skor_v7_d.txt"))
    lengan = {}
    for i in range(N_PESAN):
        lengan[("A7c", i)] = v7["calon"]["c"][i][0]
        lengan[("B7c", i)] = v7["calon"]["c"][i][pc[i]]
        lengan[("A7d", i)] = v7["calon"]["d"][i][0]
        lengan[("B7d", i)] = v7["calon"]["d"][i][pd[i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 7).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v7.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v7["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v7_JANGAN_DIBUKA.json"), "w"))
    print("lembar v7: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil7(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v7_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in ("A7c", "B7c", "A7d", "B7d")}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A7c": "Colab 0,5/0,8, calon pertama", "B7c": "Colab 0,5/0,8 + encoder",
            "A7d": "vocab DIALOG 0,5/0,9, calon pertama", "B7d": "vocab DIALOG 0,5/0,9 + encoder"}
    for l in ("A7c", "B7c", "A7d", "B7d"):
        v = list(per[l].values())
        print("  %-4s %-36s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B7d", "B7c"), ("A7d", "A7c")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V8 (30 Sep): SKALA. Tiga generator vocab_cerita di korpus Colab yang sama:
#     c = generator Colab LAMA (d116, batch 1, lr 6e-4, double)       ppl val 22,2   suhu 0,5 top_p 0,8
#     e = skala_d116 (pipa baru: batch 16, lr 4,8e-3, df64)           ppl val 18,7   terkalibrasi
#     f = skala_d232 (pipa baru, 3,18 jt param, lr 2,4e-3)            ppl val 15,0   terkalibrasi
# Kalibrasi e & f: `python pilih_dekode2.py skala` (pesan, grid, aturan SAMA dengan v7).
# Pesan v5, seed per calon 7000 + 8k + j untuk SEMUA generator; calon c DIAMBIL dari v7 (pengaturan & seed
# identik -> balasan identik), begitu pula skor encodernya (skor_v7_c.txt). Encoder pemilih sama.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG B8f lawan B8c (konfigurasi produksi: generator + encoder).
# Sekunder: B8f lawan B8e (kapasitas bersih, pipa sama), B8e lawan B8c (pipa baru, ukuran sama);
# WAJAR dilaporkan berdampingan; lengan A (calon pertama) = mutu generator tanpa pemilih.
def siapkan8(peng_e, peng_f):
    v7 = json.load(io.open(os.path.join(DIR, "calon_v7.json"), encoding="utf-8"))
    peng = {"e": ("checkpoints/skala_d116.bin",) + peng_e, "f": ("checkpoints/skala_d232.bin",) + peng_f}
    out = {"pesan": v7["pesan"], "pengaturan": {"c": list(PENGATURAN_V7["c"])}, "calon": {"c": v7["calon"]["c"]}}
    for kode, (ck, suhu, top_p) in peng.items():
        out["pengaturan"][kode] = [ck, suhu, top_p]
        semua = []
        for k, p in enumerate(v7["pesan"]):
            semua.append([bangkitkan(ck, p, suhu, top_p, seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
            if (k + 1) % 25 == 0:
                print("  v8 %s: %d/%d" % (kode, k + 1, N_PESAN), flush=True)
        out["calon"][kode] = semua
        with io.open(os.path.join(DIR, "calon_v8_%s.txt" % kode), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(v7["pesan"], semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
        print("  %s: calon kosong %d" % (kode, sum(1 for cs in semua for c in cs if not c)))
    json.dump(out, io.open(os.path.join(DIR, "calon_v8.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V8 = ("A8c", "B8c", "A8e", "B8e", "A8f", "B8f")


def lembar8():
    v8 = json.load(io.open(os.path.join(DIR, "calon_v8.json"), encoding="utf-8"))
    pilih = {"c": _pilih(os.path.join(DIR, "skor_v7_c.txt")),
             "e": _pilih(os.path.join(DIR, "skor_v8_e.txt")),
             "f": _pilih(os.path.join(DIR, "skor_v8_f.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("c", "e", "f"):
            lengan[("A8" + g, i)] = v8["calon"][g][i][0]
            lengan[("B8" + g, i)] = v8["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 8).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v8.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v8["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v8_JANGAN_DIBUKA.json"), "w"))
    print("lembar v8: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil8(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v8_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V8}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A8c": "LAMA d116, calon pertama", "B8c": "LAMA d116 + encoder",
            "A8e": "skala d116, calon pertama", "B8e": "skala d116 + encoder",
            "A8f": "skala d232, calon pertama", "B8f": "skala d232 + encoder"}
    for l in LENGAN_V8:
        v = list(per[l].values())
        print("  %-4s %-28s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B8f", "B8c"), ("B8f", "B8e"), ("B8e", "B8c"), ("A8f", "A8c"), ("A8f", "A8e"), ("A8e", "A8c")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V9 (30 Sep): SFT. f = skala_d232 DASAR (calon & skor encoder DIAMBIL dari v8: pengaturan 0,7/0,9 & seed
# identik), s = sft_d232 (skala_d232 + 1 epoch SFT pasangan pesan->balasan, loss hanya di balasan),
# nucleus terkalibrasi sendiri (`pilih_dekode2.py sft`). Pesan v5, seed 7000 + 8k + j, encoder sama.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG B9s lawan B9f. Sekunder: A9s lawan A9f (tanpa pemilih);
# WAJAR dilaporkan berdampingan.
def siapkan9(peng_s):
    v8 = json.load(io.open(os.path.join(DIR, "calon_v8.json"), encoding="utf-8"))
    ck = "checkpoints/sft_d232.bin"
    out = {"pesan": v8["pesan"], "pengaturan": {"f": v8["pengaturan"]["f"], "s": [ck, peng_s[0], peng_s[1]]},
           "calon": {"f": v8["calon"]["f"]}}
    semua = []
    for k, p in enumerate(v8["pesan"]):
        semua.append([bangkitkan(ck, p, peng_s[0], peng_s[1], seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
        if (k + 1) % 25 == 0:
            print("  v9 s: %d/%d" % (k + 1, N_PESAN), flush=True)
    out["calon"]["s"] = semua
    with io.open(os.path.join(DIR, "calon_v9_s.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v8["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  s: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v9.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V9 = ("A9f", "B9f", "A9s", "B9s")


def lembar9():
    v9 = json.load(io.open(os.path.join(DIR, "calon_v9.json"), encoding="utf-8"))
    pilih = {"f": _pilih(os.path.join(DIR, "skor_v8_f.txt")), "s": _pilih(os.path.join(DIR, "skor_v9_s.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("f", "s"):
            lengan[("A9" + g, i)] = v9["calon"][g][i][0]
            lengan[("B9" + g, i)] = v9["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 9).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v9.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v9["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): v for k, v in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v9_JANGAN_DIBUKA.json"), "w"))
    print("lembar v9: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil9(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v9_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V9}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A9f": "d232 DASAR, calon pertama", "B9f": "d232 DASAR + encoder",
            "A9s": "d232 SFT, calon pertama", "B9s": "d232 SFT + encoder"}
    for l in LENGAN_V9:
        v = list(per[l].values())
        print("  %-4s %-28s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("B9s", "B9f"), ("A9s", "A9f")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V10 (30 Sep): SFT TAHAP 2. s = sft_d232 (calon & skor encoder DIAMBIL dari v9: 0,6/0,8, seed identik),
# t = sft2_d232 (sft_d232 + 2 epoch campuran data Alice + Colab 1:1), nucleus terkalibrasi sendiri
# (`pilih_dekode2.py sft2`). Pesan v5 (penjaga membuang 5.101 pasangan data Alice yang mirip pesan v5).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A10t lawan A10s -- lengan TANPA pemilih, karena v9
# menunjukkan encoder lama menurunkan wajar di atas SFT (72 -> 61). Sekunder: wajar A; lengan B dilaporkan.
def siapkan10(peng_t):
    v9 = json.load(io.open(os.path.join(DIR, "calon_v9.json"), encoding="utf-8"))
    ck = "checkpoints/sft2_d232.bin"
    out = {"pesan": v9["pesan"], "pengaturan": {"s": v9["pengaturan"]["s"], "t": [ck, peng_t[0], peng_t[1]]},
           "calon": {"s": v9["calon"]["s"]}}
    semua = []
    for k, p in enumerate(v9["pesan"]):
        semua.append([bangkitkan(ck, p, peng_t[0], peng_t[1], seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
        if (k + 1) % 25 == 0:
            print("  v10 t: %d/%d" % (k + 1, N_PESAN), flush=True)
    out["calon"]["t"] = semua
    with io.open(os.path.join(DIR, "calon_v10_t.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v9["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  t: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v10.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V10 = ("A10s", "B10s", "A10t", "B10t")


def lembar10():
    v = json.load(io.open(os.path.join(DIR, "calon_v10.json"), encoding="utf-8"))
    pilih = {"s": _pilih(os.path.join(DIR, "skor_v9_s.txt")), "t": _pilih(os.path.join(DIR, "skor_v10_t.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("s", "t"):
            lengan[("A10" + g, i)] = v["calon"][g][i][0]
            lengan[("B10" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 10).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v10.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v10_JANGAN_DIBUKA.json"), "w"))
    print("lembar v10: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil10(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v10_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V10}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A10s": "SFT1, calon pertama", "B10s": "SFT1 + encoder",
            "A10t": "SFT2 (Alice), calon pertama", "B10t": "SFT2 (Alice) + encoder"}
    for l in LENGAN_V10:
        v = list(per[l].values())
        print("  %-5s %-28s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A10t", "A10s"), ("B10t", "B10s"), ("B10t", "A10t")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V11 (30 Sep): KAPASITAS DI BAWAH SFT. s = sft_d232 (calon & skor DIAMBIL dari v9: 0,6/0,8, seed identik),
# u = sft_d116 (skala_d116 + resep SFT1 identik), nucleus terkalibrasi sendiri (`pilih_dekode2.py sft116`).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A11s lawan A11u (calon pertama, tanpa pemilih).
# Sekunder: wajar A; lengan B dilaporkan.
def siapkan11(peng_u):
    v9 = json.load(io.open(os.path.join(DIR, "calon_v9.json"), encoding="utf-8"))
    ck = "checkpoints/sft_d116.bin"
    out = {"pesan": v9["pesan"], "pengaturan": {"s": v9["pengaturan"]["s"], "u": [ck, peng_u[0], peng_u[1]]},
           "calon": {"s": v9["calon"]["s"]}}
    semua = []
    for k, p in enumerate(v9["pesan"]):
        semua.append([bangkitkan(ck, p, peng_u[0], peng_u[1], seed=7000 + N_CALON * k + j) for j in range(N_CALON)])
        if (k + 1) % 25 == 0:
            print("  v11 u: %d/%d" % (k + 1, N_PESAN), flush=True)
    out["calon"]["u"] = semua
    with io.open(os.path.join(DIR, "calon_v11_u.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v9["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  u: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v11.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V11 = ("A11s", "B11s", "A11u", "B11u")


def lembar11():
    v = json.load(io.open(os.path.join(DIR, "calon_v11.json"), encoding="utf-8"))
    pilih = {"s": _pilih(os.path.join(DIR, "skor_v9_s.txt")), "u": _pilih(os.path.join(DIR, "skor_v11_u.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("s", "u"):
            lengan[("A11" + g, i)] = v["calon"][g][i][0]
            lengan[("B11" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 11).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v11.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v11_JANGAN_DIBUKA.json"), "w"))
    print("lembar v11: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil11(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v11_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V11}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A11s": "SFT d232, calon pertama", "B11s": "SFT d232 + encoder",
            "A11u": "SFT d116, calon pertama", "B11u": "SFT d116 + encoder"}
    for l in LENGAN_V11:
        v = list(per[l].values())
        print("  %-5s %-26s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A11s", "A11u"), ("B11s", "B11u")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V12 (1 Okt): KAPASITAS LEBIH BESAR DI BAWAH SFT. s = sft_d232 (calon & skor DIAMBIL dari v9), w = sft_d464
# (skala_d464 8,93 jt, 6 epoch korpus sama, + resep SFT1 identik), nucleus terkalibrasi (`pilih_dekode2.py sft464`).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A12w lawan A12s (calon pertama, tanpa pemilih).
# Sekunder: wajar A; lengan B dilaporkan.
def siapkan12(peng_w):
    v9 = json.load(io.open(os.path.join(DIR, "calon_v9.json"), encoding="utf-8"))
    ck = "checkpoints/sft_d464.bin"
    out = {"pesan": v9["pesan"], "pengaturan": {"s": v9["pengaturan"]["s"], "w": [ck, peng_w[0], peng_w[1]]},
           "calon": {"s": v9["calon"]["s"]}}
    semua = []
    for k0 in range(0, N_PESAN, 25):                    # paralel, laporan tiap 25 pesan
        blok = range(k0, min(N_PESAN, k0 + 25))
        hasil = bangkitkan_banyak([(ck, v9["pesan"][k], peng_w[0], peng_w[1], 7000 + N_CALON * k + j)
                                   for k in blok for j in range(N_CALON)])
        semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
        print("  v12 w: %d/%d" % (blok[-1] + 1, N_PESAN), flush=True)
    out["calon"]["w"] = semua
    with io.open(os.path.join(DIR, "calon_v12_w.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v9["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  w: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v12.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V12 = ("A12s", "B12s", "A12w", "B12w")


def lembar12():
    v = json.load(io.open(os.path.join(DIR, "calon_v12.json"), encoding="utf-8"))
    pilih = {"s": _pilih(os.path.join(DIR, "skor_v9_s.txt")), "w": _pilih(os.path.join(DIR, "skor_v12_w.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("s", "w"):
            lengan[("A12" + g, i)] = v["calon"][g][i][0]
            lengan[("B12" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 12).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v12.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v12_JANGAN_DIBUKA.json"), "w"))
    print("lembar v12: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil12(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v12_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V12}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A12s": "SFT d232, calon pertama", "B12s": "SFT d232 + encoder",
            "A12w": "SFT d464, calon pertama", "B12w": "SFT d464 + encoder"}
    for l in LENGAN_V12:
        v = list(per[l].values())
        print("  %-5s %-26s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A12w", "A12s"), ("B12w", "B12s")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V13 (3 Okt): DATA. s = sft_d232 (calon & skor DIAMBIL dari v9), k = sft_k2_d232 (resep d232 + SFT1 IDENTIK,
# beda HANYA data: korpus ~41 jt token (1,8x, 154 topik baru) + SFT 1,57 jt contoh (2x)), nucleus terkalibrasi
# (`pilih_dekode2.py sftk2`). UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A13k lawan A13s (calon pertama).
# Sekunder: wajar A; lengan B dilaporkan. CATATAN: data k2 dipilih bertopik kehidupan pribadi (domain pesan v5);
# penjaga v5 membuang pesan identik/mirip, tapi kedekatan DOMAIN tetap -- kenaikan bisa sebagian efek domain.
def siapkan13(peng_k):
    v9 = json.load(io.open(os.path.join(DIR, "calon_v9.json"), encoding="utf-8"))
    ck = "checkpoints/sft_k2_d232.bin"
    out = {"pesan": v9["pesan"], "pengaturan": {"s": v9["pengaturan"]["s"], "k": [ck, peng_k[0], peng_k[1]]},
           "calon": {"s": v9["calon"]["s"]}}
    semua = []
    for k0 in range(0, N_PESAN, 25):
        blok = range(k0, min(N_PESAN, k0 + 25))
        hasil = bangkitkan_banyak([(ck, v9["pesan"][k], peng_k[0], peng_k[1], 7000 + N_CALON * k + j)
                                   for k in blok for j in range(N_CALON)])
        semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
        print("  v13 k: %d/%d" % (blok[-1] + 1, N_PESAN), flush=True)
    out["calon"]["k"] = semua
    with io.open(os.path.join(DIR, "calon_v13_k.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(v9["pesan"], semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  k: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v13.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V13 = ("A13s", "B13s", "A13k", "B13k")


def lembar13():
    v = json.load(io.open(os.path.join(DIR, "calon_v13.json"), encoding="utf-8"))
    pilih = {"s": _pilih(os.path.join(DIR, "skor_v9_s.txt")), "k": _pilih(os.path.join(DIR, "skor_v13_k.txt"))}
    lengan = {}
    for i in range(N_PESAN):
        for g in ("s", "k"):
            lengan[("A13" + g, i)] = v["calon"][g][i][0]
            lengan[("B13" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 13).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v13.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v13_JANGAN_DIBUKA.json"), "w"))
    print("lembar v13: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil13(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v13_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V13}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A13s": "SFT d232 (korpus lama), pertama", "B13s": "SFT d232 (korpus lama) + enc",
            "A13k": "SFT d232 (korpus k2), pertama", "B13k": "SFT d232 (korpus k2) + enc"}
    for l in LENGAN_V13:
        v = list(per[l].values())
        print("  %-5s %-32s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A13k", "A13s"), ("B13k", "B13s")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V14 (3 Okt): UJI PEMBEDA DATA vs DOMAIN. PESAN BARU v6 (data/uji_bicara/pesan_v6.txt, 100 pesan, ditulis Claude,
# topik di luar 130 topik tahap 1 & 154 topik tahap 2: luar angkasa, hewan aneh, fenomena alam, "kalau seandainya",
# teka-teki). Cek domain (uji_domain_v6.py, ditetapkan SEBELUM membangkitkan): rerata log2(laju kata isi tahap2/tahap1)
# v5 = +0,467 (condong ke data k2) lawan v6 = +0,080 (netral). Kedua model DIBANGKITKAN BARU pada v6 dengan pengaturan
# terkalibrasi masing-masing: s = sft_d232 (0,6/0,8), k = sft_k2_d232 (0,5/0,9); seed 8000 + 8k + j; encoder sama.
# UTAMA: NYAMBUNG A14k lawan A14s (calon pertama). Tafsir yang ditetapkan sebelumnya: kalau k2 tetap menang jelas
# di v6 -> kenaikan v13 terutama karena DATA; kalau seri -> terutama efek DOMAIN.
PENGATURAN_V14 = {"s": ("checkpoints/sft_d232.bin", 0.6, 0.8), "k": ("checkpoints/sft_k2_d232.bin", 0.5, 0.9)}


def siapkan14():
    pesan = [l.strip() for l in io.open(os.path.join(DIR, "pesan_v6.txt"), encoding="utf-8") if l.strip()]
    out = {"pesan": pesan, "pengaturan": {k: list(v) for k, v in PENGATURAN_V14.items()}, "calon": {}}
    for kode, (ck, suhu, top_p) in PENGATURAN_V14.items():
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], suhu, top_p, 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v14 %s: %d/%d" % (kode, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"][kode] = semua
        with io.open(os.path.join(DIR, "calon_v14_%s.txt" % kode), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(pesan, semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
        print("  %s: calon kosong %d" % (kode, sum(1 for cs in semua for c in cs if not c)))
    json.dump(out, io.open(os.path.join(DIR, "calon_v14.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V14 = ("A14s", "B14s", "A14k", "B14k")


def lembar14():
    v = json.load(io.open(os.path.join(DIR, "calon_v14.json"), encoding="utf-8"))
    n = len(v["pesan"])
    pilih = {g: _pilih(os.path.join(DIR, "skor_v14_%s.txt" % g)) for g in ("s", "k")}
    lengan = {}
    for i in range(n):
        for g in ("s", "k"):
            lengan[("A14" + g, i)] = v["calon"][g][i][0]
            lengan[("B14" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 14).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v14.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v14_JANGAN_DIBUKA.json"), "w"))
    print("lembar v14: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil14(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v14_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V14}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A14s": "SFT d232 korpus lama, pertama", "B14s": "SFT d232 korpus lama + enc",
            "A14k": "SFT d232 korpus k2, pertama", "B14k": "SFT d232 korpus k2 + enc"}
    for l in LENGAN_V14:
        v = list(per[l].values())
        print("  %-5s %-30s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A14k", "A14s"), ("B14k", "B14s")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V15 (6 Okt): CAKUPAN LUAS -> GENERALISASI? k = sft_k2_d232 (calon & skor v6 DIAMBIL dari v14, identik),
# t = sft_k3_d232 (resep identik, korpus tahap 3: +787 topik baru TANPA tema v6; cek domain v6 vs tahap 3 = -0,066),
# nucleus terkalibrasi (`pilih_dekode2.py sftk3`). Pesan v6, seed 8000 + 8k + j.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A15t lawan A15k di PESAN v6. Tafsir: k3 menang jelas -> cakupan
# luas MEMBUAT model menggeneralisasi ke topik yang tetap belum dilihat; seri -> generalisasi belum muncul di 3,2 jt.
def siapkan15(peng_t):
    v14 = json.load(io.open(os.path.join(DIR, "calon_v14.json"), encoding="utf-8"))
    pesan = v14["pesan"]
    ck = "checkpoints/sft_k3_d232.bin"
    out = {"pesan": pesan, "pengaturan": {"k": v14["pengaturan"]["k"], "t": [ck, peng_t[0], peng_t[1]]},
           "calon": {"k": v14["calon"]["k"]}}
    semua = []
    for k0 in range(0, len(pesan), 25):
        blok = range(k0, min(len(pesan), k0 + 25))
        hasil = bangkitkan_banyak([(ck, pesan[k], peng_t[0], peng_t[1], 8000 + N_CALON * k + j)
                                   for k in blok for j in range(N_CALON)])
        semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
        print("  v15 t: %d/%d" % (blok[-1] + 1, len(pesan)), flush=True)
    out["calon"]["t"] = semua
    with io.open(os.path.join(DIR, "calon_v15_t.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(pesan, semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  t: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v15.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V15 = ("A15k", "B15k", "A15t", "B15t")


def lembar15():
    v = json.load(io.open(os.path.join(DIR, "calon_v15.json"), encoding="utf-8"))
    n = len(v["pesan"])
    pilih = {"k": _pilih(os.path.join(DIR, "skor_v14_k.txt")), "t": _pilih(os.path.join(DIR, "skor_v15_t.txt"))}
    lengan = {}
    for i in range(n):
        for g in ("k", "t"):
            lengan[("A15" + g, i)] = v["calon"][g][i][0]
            lengan[("B15" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 15).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v15.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v15_JANGAN_DIBUKA.json"), "w"))
    print("lembar v15: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil15(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v15_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V15}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A15k": "SFT d232 korpus k2, pertama", "B15k": "SFT d232 korpus k2 + enc",
            "A15t": "SFT d232 korpus k3, pertama", "B15t": "SFT d232 korpus k3 + enc"}
    for l in LENGAN_V15:
        v = list(per[l].values())
        print("  %-5s %-30s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A15t", "A15k"), ("B15t", "B15k")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V16 (7 Okt): MENTOKKAN d232, TUAS 1 = SFT 2 EPOCH. t = sft_k3_d232 (calon & skor v6 DIAMBIL dari v15, identik),
# e = sft_k3e2_d232 (k3_d232 + SFT k3 2 epoch, resep lain identik; val balasan 2,1340 -> 2,1259), nucleus terkalibrasi
# (`pilih_dekode2.py sftk3e2`). Pesan v6, seed 8000 + 8k + j, encoder sama.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A16e lawan A16t di PESAN v6. Tafsir: e menang jelas -> SFT lebih
# lama masih tuas di d232; seri -> tuas SFT habis (seri pertama dari dua untuk vonis "d232 mentok").
# Perbandingan HANYA di dalam lembar ini (penilai bergeser antar-lembar: v15 wajar 23 vs 42).
def siapkan16(peng_e):
    v15 = json.load(io.open(os.path.join(DIR, "calon_v15.json"), encoding="utf-8"))
    pesan = v15["pesan"]
    ck = "checkpoints/sft_k3e2_d232.bin"
    out = {"pesan": pesan, "pengaturan": {"t": v15["pengaturan"]["t"], "e": [ck, peng_e[0], peng_e[1]]},
           "calon": {"t": v15["calon"]["t"]}}
    semua = []
    for k0 in range(0, len(pesan), 25):
        blok = range(k0, min(len(pesan), k0 + 25))
        hasil = bangkitkan_banyak([(ck, pesan[k], peng_e[0], peng_e[1], 8000 + N_CALON * k + j)
                                   for k in blok for j in range(N_CALON)])
        semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
        print("  v16 e: %d/%d" % (blok[-1] + 1, len(pesan)), flush=True)
    out["calon"]["e"] = semua
    with io.open(os.path.join(DIR, "calon_v16_e.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(pesan, semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  e: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v16.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V16 = ("A16t", "B16t", "A16e", "B16e")


def lembar16():
    v = json.load(io.open(os.path.join(DIR, "calon_v16.json"), encoding="utf-8"))
    n = len(v["pesan"])
    pilih = {"t": _pilih(os.path.join(DIR, "skor_v15_t.txt")), "e": _pilih(os.path.join(DIR, "skor_v16_e.txt"))}
    lengan = {}
    for i in range(n):
        for g in ("t", "e"):
            lengan[("A16" + g, i)] = v["calon"][g][i][0]
            lengan[("B16" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 16).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v16.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v16_JANGAN_DIBUKA.json"), "w"))
    print("lembar v16: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil16(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v16_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V16}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A16t": "SFT k3 1 epoch, pertama", "B16t": "SFT k3 1 epoch + enc",
            "A16e": "SFT k3 2 epoch, pertama", "B16e": "SFT k3 2 epoch + enc"}
    for l in LENGAN_V16:
        v = list(per[l].values())
        print("  %-5s %-30s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A16e", "A16t"), ("B16e", "B16t")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V17 (7 Okt): MENTOKKAN d232, TUAS 2 = PRETRAINING LEBIH LAMA. t = sft_k3_d232 (juara; calon & skor v6 DIAMBIL dari
# v15, identik), p = sft_k3e8_d232 (k3 8 epoch dalam satu cosine, val pretraining 2,7917 -> 2,7493; + SFT k3 1 epoch
# resep identik, val balasan 2,1340 -> 2,0976), nucleus terkalibrasi (`pilih_dekode2.py sftk3e8`). Pesan v6, seed
# 8000 + 8k + j, encoder sama.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A17p lawan A17t di PESAN v6. Tafsir: p menang jelas -> pretraining
# lebih lama masih tuas; seri -> seri KEDUA berturut-turut = d232 MENTOK (aturan 6 Okt).
# Perbandingan HANYA di dalam lembar ini (penilai bergeser antar-lembar: v15 18% vs v16 29% untuk balasan identik).
def siapkan17(peng_p):
    v15 = json.load(io.open(os.path.join(DIR, "calon_v15.json"), encoding="utf-8"))
    pesan = v15["pesan"]
    ck = "checkpoints/sft_k3e8_d232.bin"
    out = {"pesan": pesan, "pengaturan": {"t": v15["pengaturan"]["t"], "p": [ck, peng_p[0], peng_p[1]]},
           "calon": {"t": v15["calon"]["t"]}}
    semua = []
    for k0 in range(0, len(pesan), 25):
        blok = range(k0, min(len(pesan), k0 + 25))
        hasil = bangkitkan_banyak([(ck, pesan[k], peng_p[0], peng_p[1], 8000 + N_CALON * k + j)
                                   for k in blok for j in range(N_CALON)])
        semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
        print("  v17 p: %d/%d" % (blok[-1] + 1, len(pesan)), flush=True)
    out["calon"]["p"] = semua
    with io.open(os.path.join(DIR, "calon_v17_p.txt"), "w", encoding="utf-8", newline="\n") as f:
        for p, cs in zip(pesan, semua):
            f.write(">> %s\n" % p)
            for c in cs:
                f.write("- %s\n" % (c if c else "..."))
            f.write("<< 1\n\n")
    print("  p: calon kosong %d" % sum(1 for cs in semua for c in cs if not c))
    json.dump(out, io.open(os.path.join(DIR, "calon_v17.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V17 = ("A17t", "B17t", "A17p", "B17p")


def lembar17():
    v = json.load(io.open(os.path.join(DIR, "calon_v17.json"), encoding="utf-8"))
    n = len(v["pesan"])
    pilih = {"t": _pilih(os.path.join(DIR, "skor_v15_t.txt")), "p": _pilih(os.path.join(DIR, "skor_v17_p.txt"))}
    lengan = {}
    for i in range(n):
        for g in ("t", "p"):
            lengan[("A17" + g, i)] = v["calon"][g][i][0]
            lengan[("B17" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 17).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v17.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v17_JANGAN_DIBUKA.json"), "w"))
    print("lembar v17: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil17(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v17_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V17}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A17t": "pretrain 4 ep + SFT, pertama", "B17t": "pretrain 4 ep + SFT + enc",
            "A17p": "pretrain 8 ep + SFT, pertama", "B17p": "pretrain 8 ep + SFT + enc"}
    for l in LENGAN_V17:
        v = list(per[l].values())
        print("  %-5s %-30s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("A17p", "A17t"), ("B17p", "B17t")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V18 (8 Okt): KAPASITAS DI KORPUS LUAS. t = sft_k3_d232 (juara, 3,18 jt, 17,2 token/param), d = sft_k3_d116 (1,27 jt,
# ~43 token/param; resep skala_d116 di korpus k3 + SFT k3 1 epoch resep identik). v11 (korpus lama): d232 43 lawan d116 23.
# DUA set pesan dalam SATU lembar (penilai bergeser antar-lembar): v6 (calon t diambil dari v15, identik) dan v7 (pesan_v7.txt,
# ditulis 8 Okt, tema di luar tahap 1-4; calon t & d dibangkitkan baru). Seed 8000 + 8k + j di kedua set, encoder sama.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A18d6 lawan A18t6 (calon pertama, pesan v6). Kedua: A di v7.
# Tafsir: seri -> di 17 token/param kapasitas d232 belum terpakai/data menghambat; d232 menang jelas -> kapasitas tetap
# menolong di korpus luas (selaras v11).
def siapkan18(peng_d):
    v15 = json.load(io.open(os.path.join(DIR, "calon_v15.json"), encoding="utf-8"))
    p6 = v15["pesan"]
    p7 = [l.strip() for l in io.open(os.path.join(DIR, "pesan_v7.txt"), encoding="utf-8") if l.strip()]
    ck_t, st, pt = v15["pengaturan"]["t"]
    ck_d = "checkpoints/sft_k3_d116.bin"
    out = {"pesan": {"6": p6, "7": p7},
           "pengaturan": {"t": [ck_t, st, pt], "d": [ck_d, peng_d[0], peng_d[1]]},
           "calon": {"t6": v15["calon"]["t"]}}
    for kode, ck, suhu, top_p, pesan in (("d6", ck_d, peng_d[0], peng_d[1], p6), ("t7", ck_t, st, pt, p7),
                                         ("d7", ck_d, peng_d[0], peng_d[1], p7)):
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], suhu, top_p, 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v18 %s: %d/%d" % (kode, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"][kode] = semua
        with io.open(os.path.join(DIR, "calon_v18_%s.txt" % kode), "w", encoding="utf-8", newline="\n") as f:
            for p, cs in zip(pesan, semua):
                f.write(">> %s\n" % p)
                for c in cs:
                    f.write("- %s\n" % (c if c else "..."))
                f.write("<< 1\n\n")
        print("  %s: calon kosong %d" % (kode, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v18.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V18 = ("A18t6", "B18t6", "A18d6", "B18d6", "A18t7", "B18t7", "A18d7", "B18d7")


def lembar18():
    v = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    skor = {"t6": "skor_v15_t.txt", "d6": "skor_v18_d6.txt", "t7": "skor_v18_t7.txt", "d7": "skor_v18_d7.txt"}
    pilih = {g: _pilih(os.path.join(DIR, f)) for g, f in skor.items()}
    lengan = {}
    for g in skor:
        for i in range(len(v["pesan"][g[1]])):
            lengan[("A18" + g, i)] = v["calon"][g][i][0]
            lengan[("B18" + g, i)] = v["calon"][g][i][pilih[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 18).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v18.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v18_JANGAN_DIBUKA.json"), "w"))
    print("lembar v18: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil18(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v18_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V18}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for s in ("6", "7"):
        print("  -- pesan v%s --" % s)
        nama = {"A18t" + s: "d232 (juara), pertama", "B18t" + s: "d232 (juara) + enc",
                "A18d" + s: "d116 korpus k3, pertama", "B18d" + s: "d116 korpus k3 + enc"}
        for l in ("A18t" + s, "B18t" + s, "A18d" + s, "B18d" + s):
            v = list(per[l].values())
            print("  %-6s %-26s nyambung %5.1f%%  wajar %5.1f%%" % (
                l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
        for x, y in (("A18d" + s, "A18t" + s), ("B18d" + s, "B18t" + s)):
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-6s lawan %-6s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V22 (13 Okt): KOLAM CALON LEBIH BESAR untuk MMI. Juara sft_k3_d232 (0,7/0,8). Kolam 32 = 8 calon lama (v15/v18, seed
# 8000 + 8k + j) + 24 calon BARU (seed 50000 + 32k + j, j = 8..31 -- terpisah dari seed lama). MMI identik (lambda 0,5, K 8,
# seed 1310) dipilih dari 32. Lengan: A = calon pertama, M8 = MMI dari 8 (pilihan v20/v19), M32 = MMI dari 32.
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG M32 lawan M8 di pesan v6. Kedua: v7, wajar.
# Tafsir: M32 menang jelas -> kolam membatasi, perbesar kolam; seri -> opsi pemilihan di d232 habis, naik kapasitas.
def siapkan22():
    v = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    ck, suhu, top_p = v["pengaturan"]["t"]
    out = {"pesan": v["pesan"], "pengaturan": {"t": [ck, suhu, top_p]}, "calon": {}}
    for s in "67":
        pesan, lama = v["pesan"][s], v["calon"]["t" + s]
        baru = []
        for k0 in range(0, len(pesan), 10):
            blok = range(k0, min(len(pesan), k0 + 10))
            hasil = bangkitkan_banyak([(ck, pesan[k], suhu, top_p, 50000 + 32 * k + j) for k in blok for j in range(8, 32)])
            baru += [hasil[i * 24:(i + 1) * 24] for i in range(len(blok))]
            print("  v22 t%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["t" + s] = [lama[i] + baru[i] for i in range(len(pesan))]
        print("  t%s: calon baru kosong %d" % (s, sum(1 for cs in baru for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v22.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V22 = ("A6", "M86", "M326", "A7", "M87", "M327")


def lembar22():
    v = json.load(io.open(os.path.join(DIR, "calon_v22.json"), encoding="utf-8"))
    baca = lambda n: [int(x) for x in io.open(os.path.join(DIR, n)).read().split()]
    p8 = {s: baca("mmi_t%s_pilih.txt" % s) for s in "67"}
    p32 = {s: baca("mmi_p%s_pilih.txt" % s) for s in "67"}
    lengan = {}
    for s in "67":
        cs = v["calon"]["t" + s]
        for i in range(len(cs)):
            assert p8[s][i] < 8
            lengan[("A" + s, i)] = cs[i][0]
            lengan[("M8" + s, i)] = cs[i][p8[s][i]]
            lengan[("M32" + s, i)] = cs[i][p32[s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 22).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v22.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v22_JANGAN_DIBUKA.json"), "w"))
    print("lembar v22: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil22(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v22_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V22}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A": "calon pertama", "M8": "MMI dari 8", "M32": "MMI dari 32"}
    for s in "67":
        print("  -- pesan v%s (sft_k3_d232) --" % s)
        for l in ("A", "M8", "M32"):
            v = list(per[l + s].values())
            print("  %-5s %-14s nyambung %5.1f%%  wajar %5.1f%%" % (
                l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
        for x, y in (("M32", "M8"), ("M32", "A"), ("M8", "A")):
            x, y = x + s, y + s
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V21 (13 Okt): MMI-BIDI lawan MMI-antiLM, nol training tambahan di generator. Satu model (sft_k3_d232, juara), kolam
# 8 calon YANG SAMA (v6 dari v15, v7 dari v18). A = calon pertama, M = MMI-antiLM (v20/v19), D = MMI-bidi
# (pilih_mmi.py siapkan_bidi: log P(r|m) + 0,5 log P(m|r), model terbalik sft_balik_k3_d232; lambda ditetapkan sebelum hasil).
# UTAMA (ditetapkan sebelum menilai): NYAMBUNG D6 lawan M6. Kedua: D lawan A, v7, wajar.
# Tafsir: D menang jelas -> model terbalik menambah tuas; seri -> MMI-antiLM sudah cukup, opsi pemilihan tertutup.
LENGAN_V21 = ("A6", "M6", "D6", "A7", "M7", "D7")


def lembar21():
    v = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    baca = lambda n: [int(x) for x in io.open(os.path.join(DIR, n)).read().split()]
    pm = {s: baca("mmi_t%s_pilih.txt" % s) for s in "67"}
    pd = {s: baca("bidi_t%s_pilih.txt" % s) for s in "67"}
    lengan = {}
    for s in "67":
        cs = v["calon"]["t" + s]
        for i in range(len(cs)):
            lengan[("A" + s, i)] = cs[i][0]
            lengan[("M" + s, i)] = cs[i][pm[s][i]]
            lengan[("D" + s, i)] = cs[i][pd[s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 21).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v21.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v21_JANGAN_DIBUKA.json"), "w"))
    print("lembar v21: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil21(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v21_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V21}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A": "calon pertama", "M": "MMI-antiLM", "D": "MMI-bidi"}
    for s in "67":
        print("  -- pesan v%s (sft_k3_d232) --" % s)
        for l in ("A" + s, "M" + s, "D" + s):
            v = list(per[l].values())
            print("  %-3s %-14s nyambung %5.1f%%  wajar %5.1f%%" % (
                l, nama[l[0]], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
        for x, y in (("D" + s, "M" + s), ("D" + s, "A" + s), ("M" + s, "A" + s)):
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-3s lawan %-3s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V19 (13 Okt): DATA UNIK (tahap 4). t = sft_k3_d232 (juara; calon v6 dari v15, v7 dari v18 -- identik), k = sft_k4_d232
# (korpus k4 ~70 jt token, ~22 token/param, resep identik; kalibrasi 0,5/0,8). Satu lembar v6 + v7. Dua cara pilih:
# A = calon pertama, M = MMI (pilih_mmi.py, lambda 0,5, seed 1310 -- sama dgn v20). Encoder lama pensiun (v20).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A_k6 lawan A_t6 (pesan v6). Kedua: M_k6 lawan M_t6; v7; dan
# SENSITIVITAS tanpa pesan v6#41 & v7#20 (kebocoran mirip yang ditemukan audit 13 Okt).
# Tafsir: k menang jelas -> data unik masih tuas di d232 (koreksi user 8 Okt terbukti); seri -> d232 dekat batas kapasitas
# di ~22 token/param, arah ke d464 + data lebih banyak.
BOCOR_V19 = {"6": {41}, "7": {20}}


def siapkan19(peng_k):
    v18 = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    ck = "checkpoints/sft_k4_d232.bin"
    out = {"pesan": v18["pesan"], "pengaturan": {"t": v18["pengaturan"]["t"], "k": [ck, peng_k[0], peng_k[1]]},
           "calon": {"t6": v18["calon"]["t6"], "t7": v18["calon"]["t7"]}}
    for s in "67":
        pesan = v18["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], peng_k[0], peng_k[1], 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v19 k%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["k" + s] = semua
        print("  k%s: calon kosong %d" % (s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v19.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


LENGAN_V19 = tuple(a + g + s for s in "67" for g in "tk" for a in "AM")


def lembar19():
    v = json.load(io.open(os.path.join(DIR, "calon_v19.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "67" for g in "tk"}
    lengan = {}
    for s in "67":
        for g in "tk":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 19).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v19.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v19_JANGAN_DIBUKA.json"), "w"))
    print("lembar v19: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil19(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v19_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V19}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"At": "juara k3, pertama", "Mt": "juara k3, MMI", "Ak": "k4, pertama", "Mk": "k4, MMI"}
    for s in "67":
        for judul, buang in (("", set()), (" TANPA pesan bocor %s" % sorted(BOCOR_V19[s]), BOCOR_V19[s])):
            print("  -- pesan v%s%s --" % (s, judul))
            if not buang:
                for l in ("At", "Mt", "Ak", "Mk"):
                    v = [per[l + s][i] for i in per[l + s]]
                    print("  %-4s %-18s nyambung %5.1f%%  wajar %5.1f%%" % (
                        l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for x, y in (("Ak", "At"), ("Mk", "Mt"), ("Mk", "Ak")):
                x, y = x + s, y + s
                for j, kr in ((0, "nyambung"), (1, "wajar")):
                    ii = [i for i in per[x] if i not in buang]
                    a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                    b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                    print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V27 (3 Nov): REPLIKASI v26 di SET PESAN BARU v8 (pesan_v8.txt, 100 pesan, ditulis Claude 3 Nov SESUDAH v26: tema di luar
# 1.071 topik k3 & di luar tema v6/v7 -- mitologi, tubuh, sejarah dunia, arsitektur dunia, psikologi, bahasa dunia, musik &
# seni dunia, angka, misteri dunia; campuran gaya di antara v6 & v7). Keakraban kata isi lawan korpus k3 (rerata log10
# laju/jt): v6 2,273, v7 2,381, v8 2,142 -- v8 PALING asing. Kenapa replikasi: v26 utama v6 seri 11:12, tapi v7 23:4
# (p = 0,0003); beda v6/v7 TIDAK dijelaskan gaya pesan maupun keakraban kata (dicek di data v26).
# t = juara sft_k3_d232 (0,7/0,8), x = sft_kontras_k3_d232 (0,5/0,8); KEDUANYA dibangkitkan baru di v8, seed 8000 + 8k + j;
# MMI lambda 0,5 seed 1310 dgn model masing-masing. Lengan A (pertama) dan M (MMI).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG A_x8 lawan A_t8. Kedua: M_x8 lawan M_t8; wajar.
# Tafsir: x menang -> efek v7 tereplikasi di set asing, objektif kontrastif tuas nyambung (juara baru); seri -> efek
# kontrastif tidak umum (v7 kebetulan/khusus topik), kembali ke audit cara melatih.
LENGAN_V27 = ("At8", "Mt8", "Ax8", "Mx8")
PENGATURAN_V27 = {"t": ("checkpoints/sft_k3_d232.bin", 0.7, 0.8), "x": ("checkpoints/sft_kontras_k3_d232.bin", 0.5, 0.8)}


def siapkan27():
    pesan = [l.strip() for l in io.open(os.path.join(DIR, "pesan_v8.txt"), encoding="utf-8") if l.strip()]
    out = {"pesan": {"8": pesan}, "pengaturan": {k: list(v) for k, v in PENGATURAN_V27.items()}, "calon": {}}
    for g, (ck, suhu, top_p) in PENGATURAN_V27.items():
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], suhu, top_p, 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v27 %s8: %d/%d" % (g, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"][g + "8"] = semua
        print("  %s8: calon kosong %d" % (g, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v27.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar27():
    v = json.load(io.open(os.path.join(DIR, "calon_v27.json"), encoding="utf-8"))
    pm = {g: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s8_pilih.txt" % g)).read().split()] for g in "tx"}
    lengan = {}
    for g in "tx":
        cs = v["calon"][g + "8"]
        for i in range(len(cs)):
            lengan[("A" + g + "8", i)] = cs[i][0]
            lengan[("M" + g + "8", i)] = cs[i][pm[g][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 27).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v27.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"]["8"][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v27_JANGAN_DIBUKA.json"), "w"))
    print("lembar v27: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil27(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v27_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V27}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"At8": "juara d232, pertama", "Mt8": "juara d232, MMI", "Ax8": "kontras d232, pertama",
            "Mx8": "kontras d232, MMI"}
    print("  -- pesan v8 --")
    for l in LENGAN_V27:
        v = list(per[l].values())
        print("  %-4s %-22s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("Ax8", "At8"), ("Mx8", "Mt8"), ("Mx8", "Ax8"), ("Mt8", "At8")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V30 (12 Nov): DATA PENGETAHUAN TULISAN CLAUDE (uji_fakta_claude.py). b = sft_k4_d464, p = checkpoint terpilih aturan dev
# (data/fakta_claude/terpilih.txt). Dekode SAMA 0,6/0,8. Pesan: 10 = pesan_v10 (100 "kenapa"; 50 tercakup / 50 tak tercakup,
# pesan_v10_belah.json), c = kontrol 100 pesan BUKAN "kenapa" dari v6-v8 (seed SEED + 30). Lengan A & M di 10, M di c.
# UTAMA (ditetapkan sebelum training): NYAMBUNG M_p lawan M_b di 50 pesan TERCAKUP. Kedua: A; tak tercakup; kontrol; wajar.
LENGAN_V30 = ("Ab10", "Mb10", "Ap10", "Mp10", "Mbc", "Mpc")


def siapkan30(ck_p):
    v28 = json.load(io.open(os.path.join(DIR, "calon_v28.json"), encoding="utf-8"))
    lain = [p for s in "678" for p in v28["pesan"][s] if not re.search(r"\bkenapa\b", p.lower())]
    pesan = {"10": [l.strip() for l in io.open(os.path.join(DIR, "pesan_v10.txt"), encoding="utf-8") if l.strip()],
             "c": random.Random(SEED + 30).sample(lain, 100)}
    atur = {"b": ("checkpoints/sft_k4_d464.bin", 0.6, 0.8), "p": (ck_p, 0.6, 0.8)}
    out = {"pesan": pesan, "pengaturan": {k: list(v) for k, v in atur.items()}, "calon": {}}
    for g, (ck, suhu, top_p) in atur.items():
        for s in ("10", "c"):
            semua = []
            for k0 in range(0, 100, 25):
                blok = range(k0, k0 + 25)
                hasil = bangkitkan_banyak([(ck, pesan[s][k], suhu, top_p, 8000 + N_CALON * k + j)
                                           for k in blok for j in range(N_CALON)])
                semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            out["calon"][g + s] = semua
            print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v30.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar30():
    v = json.load(io.open(os.path.join(DIR, "calon_v30.json"), encoding="utf-8"))
    pm = {k: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s_pilih.txt" % k)).read().split()]
          for k in ("b10", "p10", "bc", "pc")}
    lengan = {}
    for l in LENGAN_V30:
        k = l[1:]
        cs = v["calon"][k]
        for i in range(len(cs)):
            lengan[(l, i)] = cs[i][0] if l[0] == "A" else cs[i][pm[k][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[2:], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 30).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v30.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v30_JANGAN_DIBUKA.json"), "w"))
    print("lembar v30: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil30(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v30_JANGAN_DIBUKA.json")))
    belah = json.load(io.open(os.path.join(DIR, "pesan_v10_belah.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V30}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for judul, kel in (("v10 TERCAKUP (50)", set(belah["tercakup"])), ("v10 TAK TERCAKUP (50)", set(belah["tak_tercakup"])),
                       ("kontrol bukan kenapa (100)", None)):
        print("  -- %s --" % judul)
        if kel is None:
            pasangan, ii = (("Mpc", "Mbc"),), list(range(100))
        else:
            pasangan, ii = (("Mp10", "Mb10"), ("Ap10", "Ab10")), sorted(kel)
        for x, y in pasangan:
            for l in (y, x):
                v = [per[l][i] for i in ii]
                print("  %-5s nyambung %5.1f%%  wajar %5.1f%%" % (
                    l, 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V31 (12 Nov, dirancang sebelum fakta baru ditulis): PENGETAHUAN DI PRETRAINING. b = sft_audit_k4_d464 (resep audit, korpus k4),
# p = sft_pengetahuan_pt_d464 (resep IDENTIK, korpus k4 + fakta tulisan Claude; data_prep/buat_pretrain_pengetahuan.py, SFT k4
# tanpa fakta). Dekode SAMA 0,6/0,8. Pesan: 10 = pesan_v10 (tercakup/tak tercakup spt v30), 11 = pesan_v11 (100 "kenapa" ALAMI
# dari generator lain, DISEGEL sebelum fakta ditulis, data_prep/segel_v11.py), c = kontrol 100 bukan "kenapa" v6-v8 (SEED + 31).
# Lengan A & M di 10, M di 11 & c.
# UTAMA: NYAMBUNG M_p lawan M_b di 50 pesan v10 TERCAKUP (efek v30 lewat pretraining). KEDUA: v11 M (cakupan alami; diharapkan
# kecil, 100 pesan hanya peka ~15 poin); tak tercakup; kontrol; wajar. GERBANG: ukur_heldout `baru` p tak lebih buruk dari b
# (2,0507) lebih dari 0,03.
LENGAN_V31 = ("Ab10", "Mb10", "Ap10", "Mp10", "Mb11", "Mp11", "Mbc", "Mpc")
PENGATURAN_V31 = {"b": ("checkpoints/sft_audit_k4_d464.bin", 0.6, 0.8), "p": ("checkpoints/sft_pengetahuan_pt_d464.bin", 0.6, 0.8)}


def siapkan31():
    v28 = json.load(io.open(os.path.join(DIR, "calon_v28.json"), encoding="utf-8"))
    lain = [p for s in "678" for p in v28["pesan"][s] if not re.search(r"\bkenapa\b", p.lower())]
    baca = lambda n: [l.strip() for l in io.open(os.path.join(DIR, n), encoding="utf-8") if l.strip()]
    pesan = {"10": baca("pesan_v10.txt"), "11": baca("pesan_v11.txt"), "c": random.Random(SEED + 31).sample(lain, 100)}
    out = {"pesan": pesan, "pengaturan": {k: list(v) for k, v in PENGATURAN_V31.items()}, "calon": {}}
    for g, (ck, suhu, top_p) in PENGATURAN_V31.items():
        for s in ("10", "11", "c"):
            semua = []
            for k0 in range(0, 100, 25):
                blok = range(k0, k0 + 25)
                hasil = bangkitkan_banyak([(ck, pesan[s][k], suhu, top_p, 8000 + N_CALON * k + j)
                                           for k in blok for j in range(N_CALON)])
                semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            out["calon"][g + s] = semua
            print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v31.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar31():
    v = json.load(io.open(os.path.join(DIR, "calon_v31.json"), encoding="utf-8"))
    pm = {k: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s_31_pilih.txt" % k)).read().split()]
          for k in ("b10", "p10", "b11", "p11", "bc", "pc")}
    lengan = {}
    for l in LENGAN_V31:
        k = l[1:]
        cs = v["calon"][k]
        for i in range(len(cs)):
            lengan[(l, i)] = cs[i][0] if l[0] == "A" else cs[i][pm[k][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[2:], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 31).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v31.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v31_JANGAN_DIBUKA.json"), "w"))
    print("lembar v31: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil31(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v31_JANGAN_DIBUKA.json")))
    belah = json.load(io.open(os.path.join(DIR, "pesan_v10_belah.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V31}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for judul, pasangan, ii in (
            ("v10 TERCAKUP (50) -- UTAMA", (("Mp10", "Mb10"), ("Ap10", "Ab10")), sorted(belah["tercakup"])),
            ("v10 TAK TERCAKUP (50)", (("Mp10", "Mb10"), ("Ap10", "Ab10")), sorted(belah["tak_tercakup"])),
            ("v11 kenapa ALAMI (100)", (("Mp11", "Mb11"),), list(range(100))),
            ("kontrol bukan kenapa (100)", (("Mpc", "Mbc"),), list(range(100)))):
        print("  -- %s --" % judul)
        for x, y in pasangan:
            for l in (y, x):
                v = [per[l][i] for i in ii]
                print("  %-5s nyambung %5.1f%%  wajar %5.1f%%" % (
                    l, 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V32 (14 Nov, dirancang sebelum training): REHEARSAL. v31 membuktikan fakta TERTANAM lewat pretraining (recall dev 12%,
# laten 86%) tapi HILANG oleh SFT 1 epoch tanpa fakta. r = sft_rehearsal_pt_d464: SFT dari pengetahuan_pt_d464 (sama dgn v31 p)
# pada sft_k4 + pasangan fakta latih ~2% (data_prep/buat_sft_rehearsal.py; ~40 lihat/fakta; dev tetap tak dilatih), resep SFT
# IDENTIK (1 epoch, lr 3e-4, batch 16, seed 1337). b = sft_audit_k4_d464 (pembanding v31). Dekode SAMA 0,6/0,8; pesan & seed
# calon SAMA dgn v31, jadi calon b DIPAKAI ULANG dari calon_v31.json (deterministik) beserta pilihan MMI b (mmi_*_31_pilih).
# UTAMA: NYAMBUNG M_r lawan M_b di 50 pesan v10 TERCAKUP. KEDUA: v11 "kenapa" alami (cakupan tak sengaja), v10 TAK TERCAKUP
# (awasi salah-ambil fakta: v30 1:5), kontrol, wajar. GERBANG: `baru` r <= 2,0807 (b + 0,03). Diagnostik: recall dev & laten
# untuk r (harus jauh di atas b kalau rehearsal menahan fakta). Penilai buta lengan; nilai mutlak hanya sah dalam lembar ini.
LENGAN_V32 = ("Ab10", "Mb10", "Ar10", "Mr10", "Mb11", "Mr11", "Mbc", "Mrc")
PENGATURAN_V32 = {"r": ("checkpoints/sft_rehearsal_pt_d464.bin", 0.6, 0.8)}


def siapkan32():
    v31 = json.load(io.open(os.path.join(DIR, "calon_v31.json"), encoding="utf-8"))
    assert v31["pengaturan"]["b"] == ["checkpoints/sft_audit_k4_d464.bin", 0.6, 0.8]
    pesan = v31["pesan"]
    out = {"pesan": pesan, "pengaturan": {"b": v31["pengaturan"]["b"]}, "calon": {}}
    out["pengaturan"].update({k: list(v) for k, v in PENGATURAN_V32.items()})
    for s in ("10", "11", "c"):
        out["calon"]["b" + s] = v31["calon"]["b" + s]
    # Cek determinisme: 5 calon b pertama dibangkitkan ulang harus IDENTIK dgn v31 (bukti pemakaian ulang sah).
    ck, suhu, top_p = v31["pengaturan"]["b"]
    ulang = bangkitkan_banyak([(ck, pesan["10"][0], suhu, top_p, 8000 + j) for j in range(5)])
    assert ulang == v31["calon"]["b10"][0][:5], "calon b tak terulang -- jangan pakai ulang"
    print("  cek determinisme b: 5/5 identik dgn calon_v31", flush=True)
    for g, (ck, suhu, top_p) in PENGATURAN_V32.items():
        for s in ("10", "11", "c"):
            semua = []
            for k0 in range(0, 100, 25):
                blok = range(k0, k0 + 25)
                hasil = bangkitkan_banyak([(ck, pesan[s][k], suhu, top_p, 8000 + N_CALON * k + j)
                                           for k in blok for j in range(N_CALON)])
                semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            out["calon"][g + s] = semua
            print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v32.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar32():
    v = json.load(io.open(os.path.join(DIR, "calon_v32.json"), encoding="utf-8"))
    baca = lambda n: [int(x) for x in io.open(os.path.join(DIR, n)).read().split()]
    pm = {k: baca("mmi_%s_31_pilih.txt" % k) for k in ("b10", "b11", "bc")}
    pm.update({k: baca("mmi_%s_32_pilih.txt" % k) for k in ("r10", "r11", "rc")})
    lengan = {}
    for l in LENGAN_V32:
        k = l[1:]
        cs = v["calon"][k]
        for i in range(len(cs)):
            lengan[(l, i)] = cs[i][0] if l[0] == "A" else cs[i][pm[k][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[2:], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 32).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v32.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v32_JANGAN_DIBUKA.json"), "w"))
    print("lembar v32: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil32(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v32_JANGAN_DIBUKA.json")))
    belah = json.load(io.open(os.path.join(DIR, "pesan_v10_belah.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V32}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for judul, pasangan, ii in (
            ("v10 TERCAKUP (50) -- UTAMA", (("Mr10", "Mb10"), ("Ar10", "Ab10")), sorted(belah["tercakup"])),
            ("v10 TAK TERCAKUP (50)", (("Mr10", "Mb10"), ("Ar10", "Ab10")), sorted(belah["tak_tercakup"])),
            ("v11 kenapa ALAMI (100)", (("Mr11", "Mb11"),), list(range(100))),
            ("kontrol bukan kenapa (100)", (("Mrc", "Mbc"),), list(range(100)))):
        print("  -- %s --" % judul)
        for x, y in pasangan:
            for l in (y, x):
                v = [per[l][i] for i in ii]
                print("  %-5s nyambung %5.1f%%  wajar %5.1f%%" % (
                    l, 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V33 (15 Nov, dirancang sebelum training): KERAGAMAN PARAFRASE dgn DOSIS TETAP. v32 (rehearsal) menahan fakta tapi SALAH AMBIL
# FAKTA ~70%; diag_ambil_fakta.py: BM25 pesan->fakta top1 96% lawan model 16-26% -> pemetaan tanya->fakta belum dipelajari.
# q = sft_parafrase_pt_d464: resep IDENTIK v32 (SFT 1 epoch dari pengetahuan_pt_d464, lr 3e-4, batch 16, seed 1337) pada
# sft_k4 + pasangan fakta (data_prep/buat_sft_parafrase.py): pertanyaan lama v32 + ~9 parafrase baru per fakta (median 13 tanya
# per fakta, lawan ~4), TEPAT 40 lihat/fakta (v32 ~39) -> satu variabel = keragaman. Pembanding r = sft_rehearsal_pt_d464 (v32);
# calon & MMI r DIPAKAI ULANG dari calon_v32.json / mmi_*_32 (cek determinisme), tapi SEMUA lengan dinilai ulang buta di lembar baru.
# UTAMA: WAJAR M_q lawan M_r di 50 pesan v10 TERCAKUP (v32: nyambung menghukum fakta benar; wajar = jawaban benar & masuk akal).
# KEDUA: nyambung tercakup; A_q lawan A_r; v10 TAK TERCAKUP nyambung (awasi salah-ambil); v11 wajar & nyambung; kontrol nyambung
# tak boleh turun. GERBANG: `baru` q <= 2,0807. MEKANISME (otomatis, tanpa penilai; diag_ambil_fakta.py q r): top1 peringkat
# fakta benar MMI 0,5 di 50 pesan tercakup (r 13/50), recall dev (r 14,5/20,5/25,1%), laten. Tafsir: mekanisme naik & wajar naik ->
# keragaman = tuas pemetaan; mekanisme naik tapi uji seri -> pemetaan membaik tapi belum cukup terlihat di 50 pesan; mekanisme seri
# -> keragaman bukan tuasnya, berikutnya kapasitas atau objektif.
LENGAN_V33 = ("Ar10", "Mr10", "Aq10", "Mq10", "Mr11", "Mq11", "Mrc", "Mqc")
PENGATURAN_V33 = {"q": ("checkpoints/sft_parafrase_pt_d464.bin", 0.6, 0.8)}


def siapkan33():
    v32 = json.load(io.open(os.path.join(DIR, "calon_v32.json"), encoding="utf-8"))
    assert v32["pengaturan"]["r"] == ["checkpoints/sft_rehearsal_pt_d464.bin", 0.6, 0.8]
    pesan = v32["pesan"]
    out = {"pesan": pesan, "pengaturan": {"r": v32["pengaturan"]["r"]}, "calon": {}}
    out["pengaturan"].update({k: list(v) for k, v in PENGATURAN_V33.items()})
    for s in ("10", "11", "c"):
        out["calon"]["r" + s] = v32["calon"]["r" + s]
    ck, suhu, top_p = v32["pengaturan"]["r"]
    ulang = bangkitkan_banyak([(ck, pesan["10"][0], suhu, top_p, 8000 + j) for j in range(5)])
    assert ulang == v32["calon"]["r10"][0][:5], "calon r tak terulang -- jangan pakai ulang"
    print("  cek determinisme r: 5/5 identik dgn calon_v32", flush=True)
    for g, (ck, suhu, top_p) in PENGATURAN_V33.items():
        for s in ("10", "11", "c"):
            semua = []
            for k0 in range(0, 100, 25):
                blok = range(k0, k0 + 25)
                hasil = bangkitkan_banyak([(ck, pesan[s][k], suhu, top_p, 8000 + N_CALON * k + j)
                                           for k in blok for j in range(N_CALON)])
                semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            out["calon"][g + s] = semua
            print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v33.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar33():
    v = json.load(io.open(os.path.join(DIR, "calon_v33.json"), encoding="utf-8"))
    baca = lambda n: [int(x) for x in io.open(os.path.join(DIR, n)).read().split()]
    pm = {k: baca("mmi_%s_32_pilih.txt" % k) for k in ("r10", "r11", "rc")}
    pm.update({k: baca("mmi_%s_33_pilih.txt" % k) for k in ("q10", "q11", "qc")})
    lengan = {}
    for l in LENGAN_V33:
        k = l[1:]
        cs = v["calon"][k]
        for i in range(len(cs)):
            lengan[(l, i)] = cs[i][0] if l[0] == "A" else cs[i][pm[k][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[2:], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 33).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v33.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v33_JANGAN_DIBUKA.json"), "w"))
    print("lembar v33: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil33(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v33_JANGAN_DIBUKA.json")))
    belah = json.load(io.open(os.path.join(DIR, "pesan_v10_belah.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V33}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    for judul, pasangan, ii in (
            ("v10 TERCAKUP (50) -- UTAMA = WAJAR Mq10 lawan Mr10", (("Mq10", "Mr10"), ("Aq10", "Ar10")), sorted(belah["tercakup"])),
            ("v10 TAK TERCAKUP (50)", (("Mq10", "Mr10"), ("Aq10", "Ar10")), sorted(belah["tak_tercakup"])),
            ("v11 kenapa ALAMI (100)", (("Mq11", "Mr11"),), list(range(100))),
            ("kontrol bukan kenapa (100)", (("Mqc", "Mrc"),), list(range(100)))):
        print("  -- %s --" % judul)
        for x, y in pasangan:
            for l in (y, x):
                v = [per[l][i] for i in ii]
                print("  %-5s nyambung %5.1f%%  wajar %5.1f%%" % (
                    l, 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-5s lawan %-5s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V29 (6 Nov): PILOT DATA "KENAPA". b = sft_k4_d464, p = sft_kenapa_d464 (SFT lanjutan dari b: 4 rb pasangan tanya_pengetahuan
# tersaring topik uji + sampel k4 sama banyak; jalankan_kenapa_pilot.ps1). Dekode SAMA 0,6/0,8 -- hanya data yang beda. Pesan:
# 9 = pesan_v9 (100 "kenapa" pengetahuan baru, topik dibuang dari data pilot), c = kontrol 100 pesan BUKAN "kenapa" dari v6-v8
# (acak, seed SEED + 29). Seed calon 8000 + 8k + j. Satu lembar, lengan A & M di 9, M di c.
# UTAMA (ditetapkan sebelum training): NYAMBUNG M_p9 lawan M_b9. Kedua: A_p9 lawan A_b9; wajar; kontrol M_pc lawan M_bc (tak boleh
# turun); ukur_heldout loss `baru`.
# Tafsir: p menang & kontrol tak turun -> bentuk data penyebabnya, lanjut generasi 20-50 rb pasangan; seri -> BELUM menutup
# (hanya ~700 "kenapa"), baru tahap generasi yang memutuskan.
LENGAN_V29 = ("Ab9", "Mb9", "Ap9", "Mp9", "Mbc", "Mpc")
PENGATURAN_V29 = {"b": ("checkpoints/sft_k4_d464.bin", 0.6, 0.8), "p": ("checkpoints/sft_kenapa_d464.bin", 0.6, 0.8)}


def siapkan29():
    v28 = json.load(io.open(os.path.join(DIR, "calon_v28.json"), encoding="utf-8"))
    lain = [p for s in "678" for p in v28["pesan"][s] if not re.search(r"\bkenapa\b", p.lower())]
    pesan = {"9": [l.strip() for l in io.open(os.path.join(DIR, "pesan_v9.txt"), encoding="utf-8") if l.strip()],
             "c": random.Random(SEED + 29).sample(lain, 100)}
    out = {"pesan": pesan, "pengaturan": {k: list(v) for k, v in PENGATURAN_V29.items()}, "calon": {}}
    for g, (ck, suhu, top_p) in PENGATURAN_V29.items():
        for s in "9c":
            semua = []
            for k0 in range(0, 100, 25):
                blok = range(k0, k0 + 25)
                hasil = bangkitkan_banyak([(ck, pesan[s][k], suhu, top_p, 8000 + N_CALON * k + j)
                                           for k in blok for j in range(N_CALON)])
                semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
                print("  v29 %s%s: %d/100" % (g, s, blok[-1] + 1), flush=True)
            out["calon"][g + s] = semua
            print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v29.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar29():
    v = json.load(io.open(os.path.join(DIR, "calon_v29.json"), encoding="utf-8"))
    pm = {k: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s_pilih.txt" % k)).read().split()]
          for k in ("b9", "p9", "bc", "pc")}
    lengan = {}
    for l in LENGAN_V29:
        k = l[1:]
        cs = v["calon"][k]
        for i in range(len(cs)):
            lengan[(l, i)] = cs[i][0] if l[0] == "A" else cs[i][pm[k][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 29).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v29.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v29_JANGAN_DIBUKA.json"), "w"))
    print("lembar v29: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil29(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v29_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V29}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"Ab9": "lama, kenapa, pertama", "Mb9": "lama, kenapa, MMI", "Ap9": "pilot, kenapa, pertama",
            "Mp9": "pilot, kenapa, MMI", "Mbc": "lama, kontrol, MMI", "Mpc": "pilot, kontrol, MMI"}
    for l in LENGAN_V29:
        v = list(per[l].values())
        print("  %-4s %-24s nyambung %5.1f%%  wajar %5.1f%%" % (
            l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
    for x, y in (("Mp9", "Mb9"), ("Ap9", "Ab9"), ("Mpc", "Mbc"), ("Mp9", "Ap9")):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
            b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
            print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V28 (5 Nov): PERBAIKAN AUDIT, 300 PESAN DIGABUNG. b = sft_k4_d464 (calon v6/v7 & pilihan MMI dari v24, 0,6/0,8; v8 dibangkitkan
# baru, seed sama), a = sft_audit_k4_d464 (init_fanin + offset_acak; kalibrasi sendiri pilih_dekode3.py); seed calon 8000 + 8k + j.
# Satu lembar v6 + v7 + v8, lengan A (pertama) dan M (MMI, lambda 0,5 seed 1310).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG M_a lawan M_b DIGABUNG 300 pesan. Kedua: A_a lawan A_b; wajar; per set.
# Sensitivitas: tanpa pesan bocor v19 (v6#41, v7#20).
# Tafsir: held-out -0,0048 nats/token -> seri paling mungkin; a menang -> perbaikan audit terasa di bicara; seri -> keuntungan
# likelihood sekecil ini tak terlihat di uji bicara (300 pesan hanya peka selisih >= ~9 poin).
LENGAN_V28 = tuple(a + g + s for s in "678" for g in "ba" for a in "AM")


def siapkan28(peng_a):
    v24 = json.load(io.open(os.path.join(DIR, "calon_v24.json"), encoding="utf-8"))
    ck_b, suhu_b, top_b = v24["pengaturan"]["b"]
    ck_a = "checkpoints/sft_audit_k4_d464.bin"
    pesan8 = [l.strip() for l in io.open(os.path.join(DIR, "pesan_v8.txt"), encoding="utf-8") if l.strip()]
    out = {"pesan": {"6": v24["pesan"]["6"], "7": v24["pesan"]["7"], "8": pesan8},
           "pengaturan": {"b": v24["pengaturan"]["b"], "a": [ck_a, peng_a[0], peng_a[1]]},
           "calon": {"b6": v24["calon"]["b6"], "b7": v24["calon"]["b7"]}}
    for g, s, ck, suhu, top_p in (("b", "8", ck_b, suhu_b, top_b), ("a", "6", ck_a, peng_a[0], peng_a[1]),
                                  ("a", "7", ck_a, peng_a[0], peng_a[1]), ("a", "8", ck_a, peng_a[0], peng_a[1])):
        pesan = out["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], suhu, top_p, 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v28 %s%s: %d/%d" % (g, s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"][g + s] = semua
        print("  %s%s: calon kosong %d" % (g, s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v28.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar28():
    v = json.load(io.open(os.path.join(DIR, "calon_v28.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "678" for g in "ba"}
    lengan = {}
    for s in "678":
        for g in "ba":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 28).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v28.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v28_JANGAN_DIBUKA.json"), "w"))
    print("lembar v28: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil28(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v28_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V28}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"Ab": "d464 lama, pertama", "Mb": "d464 lama, MMI", "Aa": "d464 audit, pertama", "Ma": "d464 audit, MMI"}

    def banding(x, y, set_pesan, buang):
        for j, kr in ((0, "nyambung"), (1, "wajar")):
            a = b = 0
            for s in set_pesan:
                for i in per[x + s]:
                    if i in buang.get(s, ()):
                        continue
                    a += 1 if per[x + s][i][j] and not per[y + s][i][j] else 0
                    b += 1 if per[y + s][i][j] and not per[x + s][i][j] else 0
            print("  %-8s %-3s lawan %-3s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))

    for judul, set_pesan, buang in (("GABUNGAN 300 pesan", "678", {}), ("GABUNGAN tanpa pesan bocor", "678", BOCOR_V19),
                                    ("v6", "6", {}), ("v7", "7", {}), ("v8", "8", {})):
        print("  -- %s --" % judul)
        if not buang:
            for l in ("Ab", "Mb", "Aa", "Ma"):
                v = [per[l + s][i] for s in set_pesan for i in per[l + s]]
                print("  %-3s %-20s nyambung %5.1f%%  wajar %5.1f%%" % (
                    l, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
        for x, y in (("Ma", "Mb"), ("Aa", "Ab"), ("Ma", "Aa")):
            banding(x, y, set_pesan, buang)


# V26 (3 Nov): GANTI CARA MELATIH -- SFT KONTRASTIF. t = juara sft_k3_d232 (calon & pilihan MMI mmi_t6/t7 dari v24,
# identik v19/v20), x = sft_kontras_k3_d232 (awal k3_d232 & resep SFT IDENTIK juara; loss + 0,5 x engsel "balasan lebih
# mungkin di bawah pesannya sendiri daripada pesan contoh lain sebatch, margin 1,0 nats/token"; val 2,1856 lawan 2,1340,
# selisih val 0,912 lawan 0,437). Kalibrasi x sendiri (pilih_dekode2.py sftkontras); seed calon 8000 + 8k + j. Satu
# lembar v6 + v7, lengan A (pertama) dan M (MMI, lambda 0,5 seed 1310).
# UTAMA (ditetapkan sebelum training, jalankan_sft_kontras_k3_d232.ps1): NYAMBUNG A_x6 lawan A_t6 (pesan v6) -- tujuannya
# model memilih balasan khas SENDIRI tanpa MMI. Kedua: M_x6 lawan M_t6; v7; wajar (risiko: val loss naik).
# Sensitivitas: tanpa pesan bocor v19 (v6#41, v7#20).
# Tafsir: x menang -> loss SFT biasa penghambat nyambung, objektif tuasnya; seri -> selisih likelihood lebih besar tak
# menjelma balasan yang nyambung (MMI tetap cara di waktu dekode).
LENGAN_V26 = tuple(a + g + s for s in "67" for g in "tx" for a in "AM")


def siapkan26(peng_x):
    v24 = json.load(io.open(os.path.join(DIR, "calon_v24.json"), encoding="utf-8"))
    ck = "checkpoints/sft_kontras_k3_d232.bin"
    out = {"pesan": v24["pesan"], "pengaturan": {"t": v24["pengaturan"]["t"], "x": [ck, peng_x[0], peng_x[1]]},
           "calon": {"t6": v24["calon"]["t6"], "t7": v24["calon"]["t7"]}}
    for s in "67":
        pesan = v24["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], peng_x[0], peng_x[1], 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v26 x%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["x" + s] = semua
        print("  x%s: calon kosong %d" % (s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v26.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar26():
    v = json.load(io.open(os.path.join(DIR, "calon_v26.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "67" for g in "tx"}
    lengan = {}
    for s in "67":
        for g in "tx":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 26).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v26.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v26_JANGAN_DIBUKA.json"), "w"))
    print("lembar v26: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil26(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v26_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V26}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"At": "juara d232, pertama", "Mt": "juara d232, MMI", "Ax": "kontras d232, pertama",
            "Mx": "kontras d232, MMI"}
    for s in "67":
        for judul, buang in (("", set()), (" TANPA pesan bocor %s" % sorted(BOCOR_V19[s]), BOCOR_V19[s])):
            print("  -- pesan v%s%s --" % (s, judul))
            if not buang:
                for l in ("At", "Mt", "Ax", "Mx"):
                    v = [per[l + s][i] for i in per[l + s]]
                    print("  %-4s %-22s nyambung %5.1f%%  wajar %5.1f%%" % (
                        l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for x, y in (("Ax", "At"), ("Mx", "Mt"), ("Mx", "Ax")):
                x, y = x + s, y + s
                for j, kr in ((0, "nyambung"), (1, "wajar")):
                    ii = [i for i in per[x] if i not in buang]
                    a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                    b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                    print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V25 (2 Nov): DATA UNIK untuk d464. b = sft_k4_d464 (calon v6/v7 & pilihan MMI mmi_b6/b7 dari v24, identik), c =
# sft_k5_d464 (korpus k5: 113 jt token = 12,7 tok/param lawan k4 7,9; tahap 5 = 1.142 topik baru; resep pretraining & SFT
# IDENTIK k4_d464). Kalibrasi c sendiri (pilih_dekode2.py sftk5d464); seed calon 8000 + 8k + j. Satu lembar v6 + v7,
# lengan A (pertama) dan M (MMI, lambda 0,5 seed 1310).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG M_c6 lawan M_b6 (pesan v6). Kedua: A_c6 lawan A_b6; v7; wajar.
# Sensitivitas: tanpa pesan bocor v19 (v6#41, v7#20).
# Tafsir: c menang -> data unik tuas untuk d464 (v24 seri karena data kurang); seri -> data 1,6x pun tak gerakkan nyambung.
LENGAN_V25 = tuple(a + g + s for s in "67" for g in "bc" for a in "AM")


def siapkan25(peng_c):
    v24 = json.load(io.open(os.path.join(DIR, "calon_v24.json"), encoding="utf-8"))
    ck = "checkpoints/sft_k5_d464.bin"
    out = {"pesan": v24["pesan"], "pengaturan": {"b": v24["pengaturan"]["b"], "c": [ck, peng_c[0], peng_c[1]]},
           "calon": {"b6": v24["calon"]["b6"], "b7": v24["calon"]["b7"]}}
    for s in "67":
        pesan = v24["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], peng_c[0], peng_c[1], 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v25 c%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["c" + s] = semua
        print("  c%s: calon kosong %d" % (s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v25.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar25():
    v = json.load(io.open(os.path.join(DIR, "calon_v25.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "67" for g in "bc"}
    lengan = {}
    for s in "67":
        for g in "bc":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 25).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v25.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v25_JANGAN_DIBUKA.json"), "w"))
    print("lembar v25: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil25(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v25_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V25}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"Ab": "d464 k4, pertama", "Mb": "d464 k4, MMI", "Ac": "d464 k5, pertama", "Mc": "d464 k5, MMI"}
    for s in "67":
        for judul, buang in (("", set()), (" TANPA pesan bocor %s" % sorted(BOCOR_V19[s]), BOCOR_V19[s])):
            print("  -- pesan v%s%s --" % (s, judul))
            if not buang:
                for l in ("Ab", "Mb", "Ac", "Mc"):
                    v = [per[l + s][i] for i in per[l + s]]
                    print("  %-4s %-20s nyambung %5.1f%%  wajar %5.1f%%" % (
                        l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for x, y in (("Mc", "Mb"), ("Ac", "Ab"), ("Mc", "Ac")):
                x, y = x + s, y + s
                for j, kr in ((0, "nyambung"), (1, "wajar")):
                    ii = [i for i in per[x] if i not in buang]
                    a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                    b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                    print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V24 (15 Okt): KAPASITAS d464 di korpus k4 (~7,9 token unik/param, 4 epoch). t = juara sft_k3_d232 (calon v6 dari v15,
# v7 dari v18; pilihan MMI mmi_t6/t7 -- identik v19/v20), b = sft_k4_d464 (pretraining k4 val 2,6290 lawan k4_d232 2,8103;
# SFT k4 resep identik). Kalibrasi b sendiri (pilih_dekode2.py sftk4d464); seed calon 8000 + 8k + j. Satu lembar v6 + v7,
# lengan A (pertama) dan M (MMI, lambda 0,5 seed 1310).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG M_b6 lawan M_t6 (pesan v6). Kedua: A_b6 lawan A_t6; v7; wajar.
# Sensitivitas: tanpa pesan bocor v19 (v6#41, v7#20).
# Tafsir: b menang -> kapasitas menolong begitu data cukup (v12 seri karena data 2,6 token/param); seri -> kapasitas tak
# menolong bicara bahkan dengan data 3x lipat -> penghambat bukan ukuran model.
LENGAN_V24 = tuple(a + g + s for s in "67" for g in "tb" for a in "AM")


def siapkan24(peng_b):
    v18 = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    ck = "checkpoints/sft_k4_d464.bin"
    out = {"pesan": v18["pesan"], "pengaturan": {"t": v18["pengaturan"]["t"], "b": [ck, peng_b[0], peng_b[1]]},
           "calon": {"t6": v18["calon"]["t6"], "t7": v18["calon"]["t7"]}}
    for s in "67":
        pesan = v18["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], peng_b[0], peng_b[1], 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v24 b%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["b" + s] = semua
        print("  b%s: calon kosong %d" % (s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v24.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar24():
    v = json.load(io.open(os.path.join(DIR, "calon_v24.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "67" for g in "tb"}
    lengan = {}
    for s in "67":
        for g in "tb":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 24).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v24.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v24_JANGAN_DIBUKA.json"), "w"))
    print("lembar v24: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil24(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v24_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V24}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"At": "juara d232, pertama", "Mt": "juara d232, MMI", "Ab": "d464, pertama", "Mb": "d464, MMI"}
    for s in "67":
        for judul, buang in (("", set()), (" TANPA pesan bocor %s" % sorted(BOCOR_V19[s]), BOCOR_V19[s])):
            print("  -- pesan v%s%s --" % (s, judul))
            if not buang:
                for l in ("At", "Mt", "Ab", "Mb"):
                    v = [per[l + s][i] for i in per[l + s]]
                    print("  %-4s %-20s nyambung %5.1f%%  wajar %5.1f%%" % (
                        l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for x, y in (("Mb", "Mt"), ("Ab", "At"), ("Mb", "Ab")):
                x, y = x + s, y + s
                for j, kr in ((0, "nyambung"), (1, "wajar")):
                    ii = [i for i in per[x] if i not in buang]
                    a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                    b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                    print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V23 (14 Okt): BENTUK DATA SFT. k = sft_k4_d232 (calon & pilihan MMI dari v19, identik), s = sft_k4s_d232 (awal k4_d232
# yang SAMA, resep identik, data SFT tersaring: buang 14,2% pasangan yang balasannya menyambung HANYA ke giliran sebelumnya
# yang tak terlihat model -- data_prep/saring_sft_riwayat.py). Kalibrasi s sendiri (pilih_dekode2.py sftk4s); seed calon
# 8000 + 8k + j (sama dgn v19). Satu lembar v6 + v7, lengan A (pertama) dan M (MMI, pilih_mmi.py lambda 0,5 seed 1310).
# UTAMA (ditetapkan sebelum membangkitkan): NYAMBUNG M_s6 lawan M_k6 (pesan v6). Kedua: A_s6 lawan A_k6; v7.
# Sensitivitas: tanpa pesan bocor v19 (v6#41, v7#20).
# Tafsir: s menang -> BENTUK data SFT tuas (balasan tanpa dasar di pesan meracuni "nyambung"); lanjut ke riwayat-di-input.
# Seri -> saringan kata ini tak cukup / bukan penghambat.
LENGAN_V23 = tuple(a + g + s for s in "67" for g in "ks" for a in "AM")


def siapkan23(peng_s):
    v19 = json.load(io.open(os.path.join(DIR, "calon_v19.json"), encoding="utf-8"))
    ck = "checkpoints/sft_k4s_d232.bin"
    out = {"pesan": v19["pesan"], "pengaturan": {"k": v19["pengaturan"]["k"], "s": [ck, peng_s[0], peng_s[1]]},
           "calon": {"k6": v19["calon"]["k6"], "k7": v19["calon"]["k7"]}}
    for s in "67":
        pesan = v19["pesan"][s]
        semua = []
        for k0 in range(0, len(pesan), 25):
            blok = range(k0, min(len(pesan), k0 + 25))
            hasil = bangkitkan_banyak([(ck, pesan[k], peng_s[0], peng_s[1], 8000 + N_CALON * k + j)
                                       for k in blok for j in range(N_CALON)])
            semua += [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(len(blok))]
            print("  v23 s%s: %d/%d" % (s, blok[-1] + 1, len(pesan)), flush=True)
        out["calon"]["s" + s] = semua
        print("  s%s: calon kosong %d" % (s, sum(1 for cs in semua for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v23.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lembar23():
    v = json.load(io.open(os.path.join(DIR, "calon_v23.json"), encoding="utf-8"))
    pm = {g + s: [int(x) for x in io.open(os.path.join(DIR, "mmi_%s%s_pilih.txt" % (g, s))).read().split()]
          for s in "67" for g in "ks"}
    lengan = {}
    for s in "67":
        for g in "ks":
            cs = v["calon"][g + s]
            for i in range(len(cs)):
                lengan[("A" + g + s, i)] = cs[i][0]
                lengan[("M" + g + s, i)] = cs[i][pm[g + s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 23).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v23.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal if bal else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v23_JANGAN_DIBUKA.json"), "w"))
    print("lembar v23: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil23(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v23_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V23}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"Ak": "k4, pertama", "Mk": "k4, MMI", "As": "k4 saring, pertama", "Ms": "k4 saring, MMI"}
    for s in "67":
        for judul, buang in (("", set()), (" TANPA pesan bocor %s" % sorted(BOCOR_V19[s]), BOCOR_V19[s])):
            print("  -- pesan v%s%s --" % (s, judul))
            if not buang:
                for l in ("Ak", "Mk", "As", "Ms"):
                    v = [per[l + s][i] for i in per[l + s]]
                    print("  %-4s %-20s nyambung %5.1f%%  wajar %5.1f%%" % (
                        l + s, nama[l], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
            for x, y in (("Ms", "Mk"), ("As", "Ak"), ("Ms", "As")):
                x, y = x + s, y + s
                for j, kr in ((0, "nyambung"), (1, "wajar")):
                    ii = [i for i in per[x] if i not in buang]
                    a = sum(1 for i in ii if per[x][i][j] and not per[y][i][j])
                    b = sum(1 for i in ii if per[y][i][j] and not per[x][i][j])
                    print("  %-8s %-4s lawan %-4s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


# V20 (13 Okt): PEMILIHAN BALASAN MMI, nol training. Satu model (sft_k3_d232, juara), kolam 8 calon YANG SAMA (v6 dari v15,
# v7 dari v18). Tiga cara memilih: A = calon pertama, B = encoder (skor lama), M = MMI (pilih_mmi.py: log P(r|m) - 0,5 log P(r),
# P(r) = rata P(r|m') atas 8 pesan lain; lambda ditetapkan SEBELUM hasil, tanpa penyetelan).
# UTAMA (ditetapkan sebelum menilai): NYAMBUNG M6 lawan A6 (pesan v6). Kedua: M lawan B, dan v7.
# Tafsir: M menang jelas -> kolam memang menyimpan balasan yang lebih nyambung & MMI menemukannya (tuas tanpa CU);
# seri -> MMI tak menolong di skala ini; lanjut ke model terbalik P(m|r) hanya bila ada tanda arah.
LENGAN_V20 = ("A6", "B6", "M6", "A7", "B7", "M7")


def lembar20():
    v = json.load(io.open(os.path.join(DIR, "calon_v18.json"), encoding="utf-8"))
    pilih_b = {"6": _pilih(os.path.join(DIR, "skor_v15_t.txt")), "7": _pilih(os.path.join(DIR, "skor_v18_t7.txt"))}
    pilih_m = {s: [int(x) for x in io.open(os.path.join(DIR, "mmi_t%s_pilih.txt" % s)).read().split()] for s in "67"}
    lengan = {}
    for s in "67":
        cs = v["calon"]["t" + s]
        for i in range(len(cs)):
            lengan[("A" + s, i)] = cs[i][0]
            lengan[("B" + s, i)] = cs[i][pilih_b[s][i]]
            lengan[("M" + s, i)] = cs[i][pilih_m[s][i]]
    unik, kunci = {}, {}
    for (l, i), bal in lengan.items():
        k = (l[-1], i, bal)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, i])
    urut = list(unik.items())
    random.Random(SEED + 20).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v20.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for m, ((s, i, bal), lama) in enumerate(urut):
            id_baru[lama] = m
            f.write("%d\t%s\t%s\t\t\n" % (m, v["pesan"][s][i], bal))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v20_JANGAN_DIBUKA.json"), "w"))
    print("lembar v20: %d butir unik (dari %d balasan)" % (len(urut), len(lengan)))


def hasil20(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v20_JANGAN_DIBUKA.json")))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {l: {} for l in LENGAN_V20}
    for idb, pasang in kunci.items():
        for l, i in pasang:
            per[l][i] = nilai[idb]
    nama = {"A": "calon pertama", "B": "pilihan encoder", "M": "pilihan MMI"}
    for s in "67":
        print("  -- pesan v%s (sft_k3_d232) --" % s)
        for l in ("A" + s, "B" + s, "M" + s):
            v = list(per[l].values())
            print("  %-3s %-16s nyambung %5.1f%%  wajar %5.1f%%" % (
                l, nama[l[0]], 100.0 * sum(a for a, _ in v) / len(v), 100.0 * sum(b for _, b in v) / len(v)))
        for x, y in (("M" + s, "A" + s), ("M" + s, "B" + s)):
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for i in per[x] if per[x][i][j] and not per[y][i][j])
                b = sum(1 for i in per[x] if per[y][i][j] and not per[x][i][j])
                print("  %-8s %-3s lawan %-3s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


def _peng(s):
    suhu, top_p = s.split(",")
    return (float(suhu), float(top_p))


def main():
    a = sys.argv[1:]
    if a[:1] == ["siapkan27"]:
        siapkan27()
        return
    if a[:1] == ["lembar27"]:
        lembar27()
        return
    if a[:1] == ["hasil27"] and len(a) == 2:
        hasil27(a[1])
        return
    if a[:1] == ["siapkan31"]:
        siapkan31()
        return
    if a[:1] == ["lembar31"]:
        lembar31()
        return
    if a[:1] == ["hasil31"] and len(a) == 2:
        hasil31(a[1])
        return
    if a[:1] == ["siapkan33"]:
        siapkan33()
        return
    if a[:1] == ["lembar33"]:
        lembar33()
        return
    if a[:1] == ["hasil33"] and len(a) == 2:
        hasil33(a[1])
        return
    if a[:1] == ["siapkan32"]:
        siapkan32()
        return
    if a[:1] == ["lembar32"]:
        lembar32()
        return
    if a[:1] == ["hasil32"] and len(a) == 2:
        hasil32(a[1])
        return
    if a[:1] == ["siapkan30"] and len(a) == 2:
        siapkan30(a[1])
        return
    if a[:1] == ["lembar30"]:
        lembar30()
        return
    if a[:1] == ["hasil30"] and len(a) == 2:
        hasil30(a[1])
        return
    if a[:1] == ["siapkan29"]:
        siapkan29()
        return
    if a[:1] == ["lembar29"]:
        lembar29()
        return
    if a[:1] == ["hasil29"] and len(a) == 2:
        hasil29(a[1])
        return
    if a[:1] == ["siapkan28"] and len(a) == 2:
        siapkan28(_peng(a[1]))
        return
    if a[:1] == ["lembar28"]:
        lembar28()
        return
    if a[:1] == ["hasil28"] and len(a) == 2:
        hasil28(a[1])
        return
    if a[:1] == ["siapkan26"] and len(a) == 2:
        siapkan26(_peng(a[1]))
        return
    if a[:1] == ["lembar26"]:
        lembar26()
        return
    if a[:1] == ["hasil26"] and len(a) == 2:
        hasil26(a[1])
        return
    if a[:1] == ["siapkan25"] and len(a) == 2:
        siapkan25(_peng(a[1]))
        return
    if a[:1] == ["lembar25"]:
        lembar25()
        return
    if a[:1] == ["hasil25"] and len(a) == 2:
        hasil25(a[1])
        return
    if a[:1] == ["siapkan24"] and len(a) == 2:
        siapkan24(_peng(a[1]))
        return
    if a[:1] == ["lembar24"]:
        lembar24()
        return
    if a[:1] == ["hasil24"] and len(a) == 2:
        hasil24(a[1])
        return
    if a[:1] == ["siapkan23"] and len(a) == 2:
        siapkan23(_peng(a[1]))
        return
    if a[:1] == ["lembar23"]:
        lembar23()
        return
    if a[:1] == ["hasil23"] and len(a) == 2:
        hasil23(a[1])
        return
    if a[:1] == ["siapkan22"]:
        siapkan22()
        return
    if a[:1] == ["lembar22"]:
        lembar22()
        return
    if a[:1] == ["hasil22"] and len(a) == 2:
        hasil22(a[1])
        return
    if a[:1] == ["lembar21"]:
        lembar21()
        return
    if a[:1] == ["hasil21"] and len(a) == 2:
        hasil21(a[1])
        return
    if a[:1] == ["siapkan19"] and len(a) == 2:
        siapkan19(_peng(a[1]))
        return
    if a[:1] == ["lembar19"]:
        lembar19()
        return
    if a[:1] == ["hasil19"] and len(a) == 2:
        hasil19(a[1])
        return
    if a[:1] == ["lembar20"]:
        lembar20()
        return
    if a[:1] == ["hasil20"] and len(a) == 2:
        hasil20(a[1])
        return
    if a[:1] == ["siapkan18"] and len(a) == 2:
        siapkan18(_peng(a[1]))
        return
    if a[:1] == ["lembar18"]:
        lembar18()
        return
    if a[:1] == ["hasil18"] and len(a) == 2:
        hasil18(a[1])
        return
    if a[:1] == ["siapkan17"] and len(a) == 2:
        siapkan17(_peng(a[1]))
        return
    if a[:1] == ["lembar17"]:
        lembar17()
        return
    if a[:1] == ["hasil17"] and len(a) == 2:
        hasil17(a[1])
        return
    if a[:1] == ["siapkan16"] and len(a) == 2:
        siapkan16(_peng(a[1]))
        return
    if a[:1] == ["lembar16"]:
        lembar16()
        return
    if a[:1] == ["hasil16"] and len(a) == 2:
        hasil16(a[1])
        return
    if a[:1] == ["siapkan15"] and len(a) == 2:
        siapkan15(_peng(a[1]))
        return
    if a[:1] == ["lembar15"]:
        lembar15()
        return
    if a[:1] == ["hasil15"] and len(a) == 2:
        hasil15(a[1])
        return
    if a[:1] == ["siapkan14"]:
        siapkan14()
        return
    if a[:1] == ["lembar14"]:
        lembar14()
        return
    if a[:1] == ["hasil14"] and len(a) == 2:
        hasil14(a[1])
        return
    if a[:1] == ["siapkan13"] and len(a) == 2:
        siapkan13(_peng(a[1]))
        return
    if a[:1] == ["lembar13"]:
        lembar13()
        return
    if a[:1] == ["hasil13"] and len(a) == 2:
        hasil13(a[1])
        return
    if a[:1] == ["siapkan12"] and len(a) == 2:
        siapkan12(_peng(a[1]))
        return
    if a[:1] == ["lembar12"]:
        lembar12()
        return
    if a[:1] == ["hasil12"] and len(a) == 2:
        hasil12(a[1])
        return
    if a[:1] == ["siapkan11"] and len(a) == 2:
        siapkan11(_peng(a[1]))
        return
    if a[:1] == ["lembar11"]:
        lembar11()
        return
    if a[:1] == ["hasil11"] and len(a) == 2:
        hasil11(a[1])
        return
    if a[:1] == ["siapkan10"] and len(a) == 2:
        siapkan10(_peng(a[1]))
        return
    if a[:1] == ["lembar10"]:
        lembar10()
        return
    if a[:1] == ["hasil10"] and len(a) == 2:
        hasil10(a[1])
        return
    if a[:1] == ["siapkan9"] and len(a) == 2:
        siapkan9(_peng(a[1]))   # contoh: siapkan9 0.7,0.9
        return
    if a[:1] == ["lembar9"]:
        lembar9()
        return
    if a[:1] == ["hasil9"] and len(a) == 2:
        hasil9(a[1])
        return
    if a[:1] == ["siapkan8"] and len(a) == 3:
        siapkan8(_peng(a[1]), _peng(a[2]))   # contoh: siapkan8 0.5,0.8 0.5,0.8  (e = d116, f = d232)
        return
    if a[:1] == ["lembar8"]:
        lembar8()
        return
    if a[:1] == ["hasil8"] and len(a) == 2:
        hasil8(a[1])
        return
    if a[:1] == ["siapkan7"]:
        siapkan7()
        return
    if a[:1] == ["lembar7"]:
        lembar7()
        return
    if a[:1] == ["hasil7"] and len(a) == 2:
        hasil7(a[1])
        return
    if a[:1] == ["siapkan6"]:
        siapkan6()
        return
    if a[:1] == ["lembar6"]:
        lembar6()
        return
    if a[:1] == ["hasil6"] and len(a) == 2:
        hasil6(a[1])
        return
    if a[:1] == ["siapkan5"]:
        siapkan5()
        return
    if a[:1] == ["lembar5"]:
        lembar5()
        return
    if a[:1] == ["hasil5"] and len(a) == 2:
        hasil5(a[1])
        return
    if a[:1] == ["siapkan4"]:
        siapkan4()
        return
    if a[:1] == ["lembar4"]:
        lembar4()
        return
    if a[:1] == ["hasil4"] and len(a) == 2:
        hasil4(a[1])
        return
    if a[:1] == ["lembar3"]:
        lembar3()
        return
    if a[:1] == ["hasil3"] and len(a) == 2:
        hasil3(a[1])
        return
    if a[:1] == ["siapkan2"] and len(a) == 3:
        siapkan2(float(a[1]), float(a[2]))
        return
    if a[:1] == ["lembar2"]:
        lembar2()
        return
    if a[:1] == ["hasil2"] and len(a) == 2:
        hasil2(a[1])
        return
    if a[:1] == ["siapkan"]:
        siapkan()
    elif a[:1] == ["lembar"]:
        lembar()
    elif a[:1] == ["hasil"] and len(a) == 2:
        hasil(a[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
