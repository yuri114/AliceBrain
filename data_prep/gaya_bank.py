"""PENULISAN ULANG SELURUH BANK FAKTA KE GAYA OBROLAN (18 Nov 2026). Menyusul PILOT GAYA OBROLAN yang LOLOS
(uji_pasangan_gaya.py: user pilih gaya 35 : asli 15, p = 0,0066).

PRINSIP: PENCARIAN TIDAK BERUBAH. Indeks BM25 (bm25_fakta.Bm25Fakta) tetap dibangun dari kalimat ASLI, jadi gerbang & AMBANG
15,123 identik; hanya kalimat yang DIBACAKAN yang diganti versi gaya (gaya_untuk(j)).

ATURAN MENULIS ULANG (sama dgn pilot + satu tambahan dari pengamatan pilot):
  - isi & kebenaran SAMA: tidak menambah fakta, tidak membuang inti sebab, SEMUA angka dipertahankan;
  - santai seperti teman (boleh "soalnya", "sih", "lho", "ternyata", "nggak", "banget"), 1-2 kalimat,
    panjang <= aslinya + ~30%;
  - tidak menyesuaikan dgn pesan tertentu; tanpa pembuka generik ("Wah", "Keren") & tanpa pertanyaan ("?");
  - TAMBAHAN: subjek tetap disebut (kalimat harus bisa berdiri sendiri, mis. JANGAN mulai "Soalnya ..." tanpa subjek),
    karena fakta yang sama juga dibacakan untuk obrolan biasa, bukan hanya jawaban "kenapa".
  48 fakta yang sudah ditulis di pilot (data/uji_bicara/gaya_obrolan.tsv) dipakai, KECUALI 4 (no 5, 365, 685, 766) yang
  diawali "Soalnya" tanpa subjek -> disunting minimal di potongan supaya subjek disebut (gaya_obrolan.tsv pilot tak diubah);
  no 970 menyebut "60" sekali lebih banyak -> "angka 60" diganti "angka itu" (isi sama).

Pakai:
  python data_prep/gaya_bank.py potong    -> data/fakta_gaya/potong_NN.tsv  (no<TAB>asli<TAB>[gaya]; kolom 3 diisi)
  python data_prep/gaya_bank.py periksa   -> cek otomatis semua potongan; bila bersih -> data/fakta_gaya/fakta_gaya.tsv
"""
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DIR = os.path.join("data", "fakta_gaya")
HASIL = os.path.join(DIR, "fakta_gaya.tsv")
PILOT = os.path.join("data", "uji_bicara", "gaya_obrolan.tsv")
UKURAN = 100
RASIO_MAKS = 1.40
PEMBUKA = re.compile(r"^(wah|wow|keren|hebat|asyik|seru|oh|eh|nah|soalnya|karena|gara-gara)\b", re.I)


def _jawab():
    from bm25_fakta import Bm25Fakta
    return Bm25Fakta().jawab


def _pilot():
    out = {}
    for b in io.open(PILOT, encoding="utf-8").read().split("\n"):
        if b.strip():
            a, g = b.split("\t")
            out[a.strip()] = g.strip()
    return out


def potong():
    os.makedirs(DIR, exist_ok=True)
    jw, pil = _jawab(), _pilot()
    assert all(a in set(jw) for a in pil), "fakta pilot tak ada di bank"
    ada = [f for f in os.listdir(DIR) if f.startswith("potong_")]
    assert not ada, "potongan sudah ada -- jangan ditimpa"
    n = 0
    for k in range(0, len(jw), UKURAN):
        p = os.path.join(DIR, "potong_%02d.tsv" % (k // UKURAN))
        with io.open(p, "w", encoding="utf-8", newline="\n") as f:
            for j in range(k, min(k + UKURAN, len(jw))):
                f.write("%d\t%s\t%s\n" % (j, jw[j], pil.get(jw[j], "")))
        n += 1
    print("%d fakta (%d sudah terisi dari pilot) -> %d potongan di %s" % (len(jw), len(pil), n, DIR))


def gabung():
    """Isi kolom 3 potongan dari data/fakta_gaya/isi_NN.tsv (no<TAB>gaya); hanya baris yang masih kosong."""
    n = 0
    for fn in sorted(f for f in os.listdir(DIR) if f.startswith("isi_")):
        isi = {}
        for b in io.open(os.path.join(DIR, fn), encoding="utf-8").read().split("\n"):
            if b.strip():
                i, v = b.split("\t")
                isi[int(i)] = v.strip()
        p = os.path.join(DIR, fn.replace("isi_", "potong_"))
        L = io.open(p, encoding="utf-8").read().split("\n")
        for k, b in enumerate(L):
            if b.strip():
                x = (b.split("\t") + [""])[:3]
                j = int(x[0])
                if not x[2].strip() and j in isi:
                    x[2] = isi.pop(j); L[k] = "\t".join(x); n += 1
                elif j in isi and isi[j] == x[2].strip():
                    isi.pop(j)  # sudah digabung sebelumnya
        assert not isi, "%s: nomor tak cocok/sudah terisi: %s" % (fn, sorted(isi)[:5])
        io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L))
    print("digabung %d baris" % n)


def angka(t):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", t))


def periksa():
    jw = _jawab()
    g, masalah = {}, []
    for fn in sorted(f for f in os.listdir(DIR) if f.startswith("potong_")):
        for b in io.open(os.path.join(DIR, fn), encoding="utf-8").read().split("\n"):
            if not b.strip():
                continue
            x = b.split("\t")
            j, a, v = int(x[0]), x[1].strip(), (x[2].strip() if len(x) > 2 else "")
            if a != jw[j]:
                masalah.append("%d: kolom asli berubah" % j); continue
            if not v:
                masalah.append("%d: kosong" % j); continue
            if "\t" in v or "?" in v:
                masalah.append("%d: ada '?' / tab" % j)
            if len(v) > RASIO_MAKS * len(a):
                masalah.append("%d: terlalu panjang (%.2fx)" % (j, len(v) / len(a)))
            if angka(a) != angka(v):
                masalah.append("%d: angka beda %s -> %s" % (j, angka(a), angka(v)))
            if PEMBUKA.match(v):
                masalah.append("%d: pembuka/tanpa subjek: %s" % (j, v[:40]))
            g[j] = v
    hilang = [j for j in range(len(jw)) if j not in g]
    if hilang:
        masalah.append("belum ada: %d fakta (mis. %s)" % (len(hilang), hilang[:5]))
    r = [len(g[j]) / len(jw[j]) for j in g]
    print("terisi %d / %d | rasio panjang rata %.2f maks %.2f" % (len(g), len(jw), sum(r) / max(1, len(r)), max(r or [0])))
    if masalah:
        print("%d MASALAH:\n  " % len(masalah) + "\n  ".join(masalah[:80]))
        return
    with io.open(HASIL, "w", encoding="utf-8", newline="\n") as f:
        for j in range(len(jw)):
            f.write("%d\t%s\n" % (j, g[j]))
    print("BERSIH -> %s" % HASIL)


_CACHE = {}


def gaya_untuk(j):
    """Kalimat gaya obrolan untuk fakta indeks j (indeks Bm25Fakta)."""
    if not _CACHE:
        for b in io.open(HASIL, encoding="utf-8"):
            i, v = b.rstrip("\n").split("\t")
            _CACHE[int(i)] = v
    return _CACHE[j]


def konteks_gaya(bm, q):
    """Pengganti Bm25Fakta.konteks untuk sistem S bergaya obrolan: gerbang & pemilihan IDENTIK (indeks dari kalimat asli),
    yang dikembalikan kalimat gaya. -> (teks, indeks atau None)."""
    _, j = bm.konteks(q)
    return (gaya_untuk(j), j) if j is not None else ("", None)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"potong": potong, "gabung": gabung, "periksa": periksa}.get(a[0] if a else "", lambda: print(__doc__))()
