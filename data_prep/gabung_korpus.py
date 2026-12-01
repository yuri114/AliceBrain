"""Menggabung XPersona + dialog hasil generasi jadi satu korpus `cocok`.

KENAPA ADA
----------
XPersona memberi 5,2 token/parameter untuk model 1.264.976 parameter; Chinchilla
menyarankan 20. Model KEKURANGAN DATA, dan waktu latihan sudah terbukti habis sebagai
tuas (validasi mendatar di ~58% sejak epoch 3 sementara akurasi latih naik 64,7% -> 80,0%).
Sepuluh batch generasi menambah 49.381 pasangan, kueri unik 100%.

PENGECOH DIAMBIL DARI SUMBER YANG SAMA -- INI YANG PALING PENTING DI SINI
--------------------------------------------------------------------------
Godaannya menarik pengecoh dari kolam jawaban GABUNGAN. Itu akan membuat korpusnya bisa
diselesaikan TANPA memahami makna sama sekali.

Alasannya: dua sumber punya gaya yang berbeda. XPersona hasil terjemahan mesin dari
Inggris ("saya menempatkan 6 dalam 100m dasbor"); hasil generasi ditulis langsung dalam
bahasa Indonesia sehari-hari ("Bentar aku cek dompet"). Kalau sebuah blok berisi kueri
XPersona + 1 jawaban XPersona + 2 pengecoh hasil generasi, model bisa memilih dengan
BENAR 100% hanya dengan mencocokkan GAYA, tanpa pernah melihat isinya.

Itu pengulangan cacat yang sudah pernah terjadi di proyek ini: uji PILIH terdahulu
terbaca 98% karena jawaban benar SELALU di posisi pertama -- yang terukur penyalinan
posisi, bukan pemahaman. Cacat gaya ini bentuknya sama, cuma sumbunya berbeda.

Maka: blok XPersona mendapat pengecoh XPersona, blok generasi mendapat pengecoh generasi.
Posisi jawaban benar tetap diacak.

VALIDASI TIDAK DISENTUH
-----------------------
`val_xpersona.txt` (3.770 blok, terjemahan MANUSIA) dipakai apa adanya supaya angkanya
sebanding dengan run XPersona yang sudah ada (jenuh di 58,5%).

KOREKSI 23 Sep: yang dipakai sebagai ujian sebenarnya BINERNYA, `data/xpersona_val.bin`.
Berkas teks `val_xpersona.txt` ternyata dibangun ulang sesudahnya dengan pengecoh berbeda,
jadi tidak cocok dengan binernya (sekarang bernama val_xpersona_BASI.txt). Skrip ini tidak
membaca berkas teks itu -- kebocoran diperiksa terhadap JSON sumbernya -- jadi hasilnya
tidak terpengaruh. Teks ujian yang benar: data/uji_dariBIN.txt. Kebocoran diperiksa
EKSPLISIT terhadap kedua sumber -- korpus `cocok` lama pernah punya 3,9% pasangan validasi
di dalam data latih dan itu menggelembungkan SETIAP angka ~2 poin sampai ketahuan
berhari-hari kemudian.

Pakai: python gabung_korpus.py
"""
import io
import json
import os
import random
import re

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SUMBER_XP = os.path.join(DIR, "xpersona", "Id_persona_train_corrected.json")
UJI_XP = os.path.join(DIR, "xpersona", "Id_persona_split_test_human_annotated.json")
GENERASI = os.path.join(DATA, "gen_gabungan.txt")
KELUAR = os.path.join(DATA, "train_gabungan.txt")
N_KANDIDAT = 3
PLACEHOLDER = re.compile(r"__[A-Z_]+__")


def muat_xpersona(path):
    d = json.load(io.open(path, encoding="utf-8"))
    out = []
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list) and len(t) == 2:
                q, a = t[0].strip(), t[1].strip()
                if q and a and not PLACEHOLDER.search(q) and not PLACEHOLDER.search(a):
                    out.append((q, a))
    return out


def muat_teks(path):
    pisah = chr(10) + chr(10)
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split(pisah):
        x = [t for t in b.strip().split(chr(10)) if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def tulis_blok(f, q, a, kolam, rnd):
    """Satu blok `cocok`; pengecoh HANYA dari kolam sumbernya sendiri."""
    pengecoh = []
    coba = 0
    while len(pengecoh) < N_KANDIDAT - 1 and coba < 50:
        coba += 1
        c = rnd.choice(kolam)
        if c != a and c not in pengecoh:
            pengecoh.append(c)
    if len(pengecoh) < N_KANDIDAT - 1:
        return False
    kand = pengecoh + [a]
    rnd.shuffle(kand)
    f.write(">> " + q + "\n")
    for k in kand:
        f.write("- " + k + "\n")
    f.write("<< " + str(kand.index(a) + 1) + "\n\n")
    return True


def main():
    rnd = random.Random(2026)

    xp = muat_xpersona(SUMBER_XP)
    gen = muat_teks(GENERASI)
    uji = muat_xpersona(UJI_XP)
    print("dibaca : XPersona %d, generasi %d, uji %d" % (len(xp), len(gen), len(uji)))

    # KEBOCORAN -- diperiksa terhadap KEDUA sumber, bukan diasumsikan.
    q_uji = set(q for q, _ in uji)
    a_uji = set(a for _, a in uji)
    n0, n1 = len(xp), len(gen)
    xp = [(q, a) for q, a in xp if q not in q_uji and a not in a_uji]
    gen = [(q, a) for q, a in gen if q not in q_uji and a not in a_uji]
    print("kebocoran: XPersona -%d (%.2f%%), generasi -%d (%.2f%%)"
          % (n0 - len(xp), 100.0 * (n0 - len(xp)) / n0,
             n1 - len(gen), 100.0 * (n1 - len(gen)) / max(1, n1)))

    # Kueri yang sama muncul di kedua sumber -> jawaban "benar" bertentangan. Sumber
    # generasi yang mengalah, karena XPersona yang jadi acuan run sebelumnya.
    q_xp = set(q for q, _ in xp)
    n2 = len(gen)
    gen = [(q, a) for q, a in gen if q not in q_xp]
    print("kueri bentrok antar sumber: generasi -%d (%.2f%%)"
          % (n2 - len(gen), 100.0 * (n2 - len(gen)) / max(1, n2)))

    kolam_xp = [a for _, a in xp]
    kolam_gen = [a for _, a in gen]

    semua = [(q, a, kolam_xp) for q, a in xp] + [(q, a, kolam_gen) for q, a in gen]
    rnd.shuffle(semua)                      # dua sumber TERCAMPUR di urutan latih

    n = 0
    with io.open(KELUAR, "w", encoding="utf-8") as f:
        for q, a, kolam in semua:
            if tulis_blok(f, q, a, kolam, rnd):
                n += 1
    print("ditulis: %s (%d blok)" % (KELUAR, n))
    print("  XPersona %d + generasi %d" % (len(xp), len(gen)))

    isi = io.open(KELUAR, encoding="utf-8").read().split("\n\n")
    lab = [b.strip().split("\n")[-1] for b in isi if b.strip()]
    h = {}
    for l in lab:
        h[l] = h.get(l, 0) + 1
    print("  sebaran label: %s" % {k: h[k] for k in sorted(h)})


if __name__ == "__main__":
    main()
