"""PROBE MAKNA: versi dev dengan jalan pintas leksikal dinetralkan di KEDUA arah.

KENAPA ADA
----------
Ujian proyek (`xpersona_val.bin`) punya patokan hitung-kata 46,4% dari acak 33,3%, jadi
setiap angka 60-an% MENCAMPUR dua kemampuan: leksikal dan makna. Tiga hari percobaan
(21-23 Sep) semuanya menabrak dinding yang sama: begitu penopang leksikal dicabut, model
jatuh ke dekat patokan. Tapi kita tidak pernah bisa MENGUKUR kemampuan makna itu sendiri.

Contoh konkret kenapa itu penting: d=116 dan d=232 (2,5x parameter) sama PERSIS 57,6% di
ujian. Kesimpulan lama: "kapasitas habis sebagai tuas". Tapi bisa jadi model besar memang
lebih paham makna, dan keuntungannya tertutup oleh jalan pintas yang dipakai keduanya.

Probe ini adalah penggaris di mana satu-satunya cara menang adalah membedakan makna.

DIBANGUN DARI DEV, BUKAN UJIAN
------------------------------
Ujian tetap tak tersentuh -- ia penggaris resmi, dan seluruh riwayat bergantung padanya.
Pasangannya diambil dari `data/dev_xpersona.txt` (3.557 pasangan, sudah bersih-bocor
terhadap latih DAN ujian).

Pengecoh diambil dari kolam JAWABAN DEV SENDIRI (aturan sumber-sama): dev terjemahan
manusia, data latih terjemahan mesin. Kalau pengecoh diambil dari kolam latih, gayanya
beda dan blok bisa diselesaikan dengan mencocokkan GAYA -- penggarisnya bocor lagi lewat
pintu lain. Dan jawaban latih sudah pernah dilihat model sebagai jawaban benar kueri lain,
yang bisa condong ke arah mana pun.

KETERBATASAN YANG HARUS IKUT DIBACA
-----------------------------------
Dev pernah dipakai MEMILIH epoch (DEVPILIH_ep3, sulit_ep4). Probe ini memakai pasangan
yang sama dengan pengecoh berbeda, jadi checkpoint hasil pilihan dev sedikit
diuntungkan. Perbandingan yang bersih adalah ep6 lawan ep6 -- epoch yang ditetapkan
SEBELUM melihat angka apa pun.

Pakai: python buat_probe_makna.py
Lalu : ./dump_cocok.exe data/probe_makna.txt data/vocab_cerita.bpe data/probe_makna.bin
"""
import io
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gabung_korpus_sulit import bangun_indeks, kata, pengecoh_sulit  # noqa: E402

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SUMBER = os.path.join(DATA, "dev_xpersona.txt")
KELUAR = os.path.join(DATA, "probe_makna.txt")


def baca_pasangan(path):
    """Ambil (kueri, jawaban BENAR) dari berkas format `cocok`."""
    out = []
    for b in io.open(path, encoding="utf-8").read().split("\n\n"):
        x = [t for t in b.split("\n") if t.strip()]
        if len(x) < 5 or not x[0].startswith(">> ") or not x[-1].startswith("<< "):
            continue
        q = x[0][3:].strip()
        kand = [t[2:].strip() for t in x[1:-1]]
        lab = int(x[-1][3:]) - 1
        out.append((q, kand[lab]))
    return out


def main():
    rnd = random.Random(4242)
    pasangan = baca_pasangan(SUMBER)
    kolam = [a for _, a in pasangan]
    tok, idf, inv = bangun_indeks(kolam)
    print("sumber : %s (%d pasangan)" % (SUMBER, len(pasangan)))

    pakai = [0.0, 0.0, 0]
    n = gagal = menang_tinggi = menang_rendah = 0
    with io.open(KELUAR, "w", encoding="utf-8", newline="\n") as f:
        for idx, (q, a) in enumerate(pasangan):
            q_set, a_set = set(kata(q)), set(kata(a))
            pengecoh = pengecoh_sulit(q_set, a_set, idx, kolam, tok, idf, inv, rnd, pakai)
            if pengecoh is None:
                gagal += 1
                continue
            kand = pengecoh + [a]
            rnd.shuffle(kand)
            label = kand.index(a)
            nilai = [len(q_set & set(kata(k))) for k in kand]
            menang_tinggi += (nilai.index(max(nilai)) == label)
            menang_rendah += (nilai.index(min(nilai)) == label)
            f.write(">> " + q + "\n")
            for k in kand:
                f.write("- " + k + "\n")
            f.write("<< " + str(label + 1) + "\n\n")
            n += 1

    print("ditulis: %s (%d blok, %d gagal)" % (KELUAR, n, gagal))
    print("  patokan kata-bersama TERTINGGI : %.1f%%" % (100.0 * menang_tinggi / n))
    print("  patokan kata-bersama TERENDAH  : %.1f%%" % (100.0 * menang_rendah / n))
    print("  (keduanya harus dekat 33,3%% -- kalau tidak, probe ini masih bocor leksikal)")


if __name__ == "__main__":
    main()
