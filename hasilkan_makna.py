"""Korpus JALUR MAKNA: parafrase ber-kata-beda + kembaran, dibangkitkan model lokal.

KENAPA ADA
----------
Run pengecoh kembaran (25-26 Sep, buat_kembar.py) mengajari model satu sisi saja:
"kalimat nyaris identik + beda 'tidak'/antonim = beda makna" (kembar_dev 46,5 -> 98,7).
Uji struktur bergerak pertama kali (11 lawan 4, p=0,016) tapi transfer belum terbukti, karena
sisi sebaliknya -- KATA BEDA, MAKNA SAMA -- tak pernah ada di data latih. Suntingan otomatis
tidak bisa membuat parafrase ber-kata-beda; butuh penulis. User memilih jalur ini (26 Sep).

APA YANG DIBANGKITKAN (per kalimat S dari korpus cerita)
-------------------------------------------------------
    P  : makna SAMA dengan S, kata/susunan BEDA
    K  : kata nyaris SAMA dengan S, makna BEDA
    K2 : makna SAMA dengan K, kata BEDA  (= makna beda dari S, kata beda dari S)
K2 wajib ada: tanpa K2, jawaban benar SELALU yang kata-samanya paling sedikit, dan model akan
belajar jalan pintas "pilih yang paling beda katanya" -- lolos uji struktur tanpa paham apa pun
(jalan pintas TERBALIK, pelajaran pengecoh sulit v1). Desain 2x2 (kata sama/beda x makna
sama/beda) dirakit di berkas terpisah sesudah pilot lolos.

KATEGORI -- DITETAPKAN SEBELUM DATA DIBUAT (26 Sep, disetujui user)
------------------------------------------------------------------
    DILATIH : negasi, kuantor, banding, peran   -> di uji struktur = DALAM-SEBARAN
    DITAHAN : waktu, relasi                      -> satu-satunya bukti TRANSFER (24 butir)
Penahanan ditegakkan di DUA tempat: kalimat sumber yang memuat konstruksi waktu/relasi dibuang,
dan keluaran yang memuatnya ditolak (POLA_TAHAN).

MODEL: alice-v2026.08.gguf (sama dengan batch dialog 18-19 Sep). Model ini di-fine-tune ke
persona Alice (gagal jadi hakim, tag persona bocor 1-4%), jadi prompt berbentuk KELANJUTAN
few-shot, bukan instruksi obrolan, dan keluaran bertag ditolak.

GERBANG PILOT: akurasi label dinilai BUTA (lembar/hasil). Di bawah ~85% -> jalur ini dihentikan
sebelum dibesarkan; label salah lebih merusak daripada tidak punya data.

PAKAI
-----
    python hasilkan_makna.py pilot <n_per_kategori> <keluaran.tsv> <seed>     (GPU, butuh aba-aba)
    python hasilkan_makna.py lembar <keluaran.tsv> <n_butir>                  (lembar buta + kunci)
    python hasilkan_makna.py hasil <keluaran.tsv>                             (buka kunci)
"""
import collections
import io
import json
import os
import random
import re
import sys
import time

MODEL = "../Project Alice/Model/alice-v2026.08.gguf"
BENIH = "data/benih_makna.tsv"
SUMBER = "data/pretrain_cerita.txt"
STRUKTUR = "data/struktur_kembar.tsv"
N_CONTOH = 6

PETUNJUK = {
    "negasi": "tambahkan atau buang kata tidak, belum, atau bukan",
    "kuantor": "ubah kata jumlah seperti semua, beberapa, tidak ada, setiap",
    "banding": "tukar dua hal yang dibandingkan",
    "peran": "tukar pelaku dan yang dikenai perbuatan",
}
# kalimat sumber per kategori (huruf kecil)
POLA_SUMBER = {
    "negasi": None,   # kalimat apa saja; separuh dipaksa bernegasi, separuh tidak
    "kuantor": re.compile(r"\b(semua|setiap|beberapa|tidak ada|sebagian|seluruh|banyak)\b"),
    "banding": re.compile(r"\blebih \w+ (dari|daripada|dibanding|dibandingkan)\b"),
    "peran": re.compile(r"^\w+( \w+)? me(m|n|ng|ny)?\w{3,} \w+"),
}
NEGASI = re.compile(r"\b(tidak|belum|bukan|tak)\b")
# KATEGORI DITAHAN -- waktu (urutan kejadian) dan relasi (peran dalam hubungan)
POLA_TAHAN = re.compile(
    r"\b(sebelum|sesudah|setelah|seusai|kemudian)\b"
    # "lalu" = urutan kejadian, KECUALI "tahun/bulan/minggu/hari lalu" (= yang silam)
    r"|(?<!tahun )(?<!bulan )(?<!minggu )(?<!hari )\blalu\b"
    r"|\b(adalah|itu|ialah|jadi|sebagai|menjadi)\s+(kakak|adik|ayah|ibu|guru|murid|nenek|"
    r"kakek|cucu|anak|bos|atasan|bawahan|dosen|paman|bibi|sepupu|istri|suami|pacar|"
    r"tetangga|majikan|pelatih)\b"
    r"|\b(cucu|atasan|bawahan|majikan)\b")
PANJANG = (4, 14)


def kata(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def jac(a, b):
    a, b = set(kata(a)), set(kata(b))
    return len(a & b) / float(len(a | b)) if a and b else 0.0


def baca_benih():
    out = collections.defaultdict(list)
    for baris in io.open(BENIH, encoding="utf-8").read().splitlines()[1:]:
        k, s, p, kk, k2 = baris.split("\t")
        out[k].append((s, p, kk, k2))
    return out


def larangan():
    """Kalimat uji struktur (+ benih) tak boleh jadi sumber."""
    lar = set()
    for f in (STRUKTUR, BENIH):
        for baris in io.open(f, encoding="utf-8").read().splitlines()[1:]:
            for t in baris.split("\t")[1:]:
                lar.add(" ".join(kata(t)))
    return lar


def kalimat_sumber(rnd, n_per, lar):
    teks = io.open(SUMBER, encoding="utf-8", errors="replace").read()
    kal = set()
    for x in re.split(r"(?<=[.!?])\s+", teks):
        x = " ".join(x.split())
        nk = len(kata(x))
        if not (PANJANG[0] <= nk <= PANJANG[1]) or not x[:1].isupper() or x[-1:] not in ".!?":
            continue
        if '"' in x or "'" in x or ":" in x or POLA_TAHAN.search(x.lower()):
            continue
        if " ".join(kata(x)) in lar:
            continue
        kal.add(x)
    kal = sorted(kal)
    rnd.shuffle(kal)
    # Kategori berpola diisi DULU (sumbernya langka), negasi terakhir; tiap kalimat hanya
    # dipakai satu kategori -- S yang sama di dua kategori = dua label berbeda untuk S sama.
    pilih, pakai = {}, set()
    for k in ("banding", "peran", "kuantor", "negasi"):
        pola = POLA_SUMBER[k]
        bebas = [x for x in kal if x not in pakai]
        if pola is None:
            neg = [x for x in bebas if NEGASI.search(x.lower())][:n_per * 4]
            pos = [x for x in bebas if not NEGASI.search(x.lower())][:n_per * 4]
            pilih[k] = [v for pair in zip(neg, pos) for v in pair]
        else:
            pilih[k] = [x for x in bebas if pola.search(x.lower())][:n_per * 8]
        pakai.update(pilih[k])
    return pilih


def prompt(kat, contoh, s):
    t = ("Untuk setiap kalimat S, tulis tiga kalimat.\n"
         "P = maknanya SAMA dengan S, tetapi memakai kata atau susunan yang berbeda.\n"
         "K = kata-katanya hampir sama dengan S, tetapi maknanya BERBEDA (" + PETUNJUK[kat] + ").\n"
         "K2 = maknanya SAMA dengan K, tetapi memakai kata yang berbeda.\n\n")
    for c in contoh:
        t += "S: %s\nP: %s\nK: %s\nK2: %s\n\n" % c
    return t + "S: " + s + "\nP:"


def urai(teks):
    m = re.match(r"\s*(.+?)\s*\nK:\s*(.+?)\s*\nK2:\s*(.+?)\s*(\n|$)", teks)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def saring(s, p, k, k2):
    """Kembalikan alasan tolak, atau None bila lolos."""
    for x in (p, k, k2):
        n = len(kata(x))
        if n < 3 or n > 30:
            return "panjang"
        if re.search(r"[\[\]<>*#]|alice", x.lower()):
            return "tag_persona"
        if POLA_TAHAN.search(x.lower()):
            return "kategori_ditahan"
    norm = [" ".join(kata(x)) for x in (s, p, k, k2)]
    if len(set(norm)) < 4:
        return "kembar_persis"
    if jac(k, s) < 0.5:
        return "K_bukan_kembaran"          # K harus berkata nyaris sama dengan S
    if jac(p, s) >= jac(k, s):
        return "P_tidak_lebih_beda"        # parafrase harus lebih beda katanya dari kembaran
    if jac(k2, k) >= 0.9:
        return "K2_sama_dengan_K"
    return None


def pilot(n_per, keluar, seed):
    rnd = random.Random(seed)
    benih = baca_benih()
    sumber = kalimat_sumber(rnd, n_per, larangan())
    for k in PETUNJUK:
        print("sumber %-8s: %d kalimat kandidat" % (k, len(sumber[k])))
    from llama_cpp import Llama
    print("memuat model ...", flush=True)
    llm = Llama(model_path=MODEL, n_ctx=2048, n_gpu_layers=-1, verbose=False, seed=seed)
    tolak = collections.Counter()
    t0 = time.time()
    n_tulis = collections.Counter()
    with io.open(keluar, "w", encoding="utf-8") as f:
        f.write("kategori\tS\tP\tK\tK2\n")
        for kat in PETUNJUK:
            for s in sumber[kat]:
                if n_tulis[kat] >= n_per:
                    break
                c = rnd.sample(benih[kat], N_CONTOH)
                r = llm(prompt(kat, c, s), max_tokens=160, temperature=0.3, top_p=0.9,
                        stop=["\n\n", "\nS:"])
                h = urai(r["choices"][0]["text"])
                if h is None:
                    tolak["format"] += 1
                    continue
                alasan = saring(s, *h)
                if alasan:
                    tolak[alasan] += 1
                    continue
                f.write("%s\t%s\t%s\t%s\t%s\n" % (kat, s, h[0], h[1], h[2]))
                f.flush()
                n_tulis[kat] += 1
            print("  %-8s ditulis %d | %.0f dtk" % (kat, n_tulis[kat], time.time() - t0), flush=True)
    tot = sum(n_tulis.values())
    print("SELESAI: %d butir, %d ditolak (%s), %.0f dtk"
          % (tot, sum(tolak.values()), dict(tolak.most_common()), time.time() - t0))
    print("keluaran: " + keluar)


def baca_hasil(path):
    return [tuple(b.split("\t")) for b in io.open(path, encoding="utf-8").read().splitlines()[1:] if b]


def lembar(path, n):
    """Lembar BUTA: pasangan (S, X) diacak, X dari P/K/K2 -- penilai tak tahu yang mana."""
    rnd = random.Random(26)
    butir = baca_hasil(path)
    per = collections.defaultdict(list)
    for b in butir:
        per[b[0]].append(b)
    ambil = [b for k in sorted(per) for b in rnd.sample(per[k], min(len(per[k]), n // len(per)))]
    pas = []
    for i, (kat, s, p, k, k2) in enumerate(ambil):
        for peran, x in (("P", p), ("K", k), ("K2", k2)):
            pas.append((i, kat, peran, s, x))
    rnd.shuffle(pas)
    dasar = os.path.splitext(path)[0]
    with io.open(dasar + "_lembar.tsv", "w", encoding="utf-8") as f:
        f.write("no\tA\tB\tsama_makna(Y/T)\n")
        for j, (_, _, _, s, x) in enumerate(pas):
            f.write("%d\t%s\t%s\t\n" % (j, s, x))
    json.dump([[i, kat, peran] for i, kat, peran, _, _ in pas],
              io.open(dasar + "_kunci.json", "w", encoding="utf-8"))
    print("lembar: %s_lembar.tsv (%d pasangan dari %d butir) -- isi kolom terakhir Y/T"
          % (dasar, len(pas), len(ambil)))


def hasil(path):
    dasar = os.path.splitext(path)[0]
    kunci = json.load(io.open(dasar + "_kunci.json", encoding="utf-8"))
    nilai = [b.split("\t")[-1].strip().upper()
             for b in io.open(dasar + "_lembar.tsv", encoding="utf-8").read().splitlines()[1:] if b]
    assert len(nilai) == len(kunci) and all(v in ("Y", "T") for v in nilai), "lembar belum lengkap"
    harap = {"P": "Y", "K": "T", "K2": "T"}
    benar = collections.defaultdict(lambda: [0, 0])
    butir_ok = collections.defaultdict(lambda: [True, None])
    for (i, kat, peran), v in zip(kunci, nilai):
        ok = v == harap[peran]
        for kunci_agr in ((kat, peran), ("SEMUA", peran)):
            benar[kunci_agr][0] += ok
            benar[kunci_agr][1] += 1
        butir_ok[i][0] &= ok
        butir_ok[i][1] = kat
    print("akurasi LABEL (penilaian buta lawan label generator):")
    for kat in sorted(set(k for k, _ in benar)):
        print("  %-8s " % kat + "  ".join(
            "%s %5.1f%% (n=%d)" % (p, 100.0 * benar[(kat, p)][0] / benar[(kat, p)][1], benar[(kat, p)][1])
            for p in ("P", "K", "K2") if (kat, p) in benar))
    per_kat = collections.defaultdict(lambda: [0, 0])
    for ok, kat in butir_ok.values():
        per_kat[kat][0] += ok
        per_kat[kat][1] += 1
        per_kat["SEMUA"][0] += ok
        per_kat["SEMUA"][1] += 1
    print("butir UTUH benar (P, K, K2 semuanya benar) -- GERBANG ~85%:")
    for kat in sorted(per_kat):
        print("  %-8s %5.1f%% (%d/%d)" % (kat, 100.0 * per_kat[kat][0] / per_kat[kat][1], *per_kat[kat]))


def periksa(path):
    """Gerbang otomatis untuk batch tulisan Claude: penyaring, duplikat lintas batch, jarak ke
    uji struktur. Menulis <batch>_lolos.tsv; berkas asli tidak diubah."""
    import glob
    butir = baca_hasil(path)
    struktur = []
    for baris in io.open(STRUKTUR, encoding="utf-8").read().splitlines()[1:]:
        struktur += baris.split("\t")[1:]
    lain = set(" ".join(kata(b[1])) for b in baca_hasil(BENIH))   # contoh di instruksi tak boleh disalin
    for f in glob.glob(os.path.join(os.path.dirname(path), "batch_*.tsv")):
        if os.path.abspath(f) != os.path.abspath(path) and not f.endswith("_lolos.tsv"):
            lain.update(" ".join(kata(b[1])) for b in baca_hasil(f) if len(b) == 5)
    tolak, lolos, lihat = collections.Counter(), [], set()
    for b in butir:
        if len(b) != 5 or b[0] not in PETUNJUK:
            tolak["format_atau_kategori"] += 1
            continue
        kunci_s = " ".join(kata(b[1]))
        if kunci_s in lihat or kunci_s in lain:
            tolak["duplikat_S"] += 1
            continue
        lihat.add(kunci_s)
        alasan = saring(*b[1:])
        if alasan:
            tolak[alasan] += 1
            continue
        dekat = max(jac(x, u) for x in b[1:] for u in struktur)
        if dekat >= 0.7:
            tolak["mirip_uji_struktur"] += 1
            continue
        lolos.append(b)
    keluar = os.path.splitext(path)[0] + "_lolos.tsv"
    with io.open(keluar, "w", encoding="utf-8") as f:
        f.write("kategori\tS\tP\tK\tK2\n")
        for b in lolos:
            f.write("\t".join(b) + "\n")
    per = collections.Counter(b[0] for b in lolos)
    print("%s: %d butir -> LOLOS %d %s | ditolak %s"
          % (path, len(butir), len(lolos), dict(per), dict(tolak.most_common())))
    print("-> " + keluar)


def main():
    a = sys.argv[1:]
    if a[:1] == ["periksa"] and len(a) == 2:
        periksa(a[1])
    elif a[:1] == ["pilot"] and len(a) == 4:
        pilot(int(a[1]), a[2], int(a[3]))
    elif a[:1] == ["lembar"] and len(a) == 3:
        lembar(a[1], int(a[2]))
    elif a[:1] == ["hasil"] and len(a) == 2:
        hasil(a[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
