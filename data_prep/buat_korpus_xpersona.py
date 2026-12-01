"""Korpus `cocok` dari XPersona Indonesia -- ujian yang tugasnya PUNYA jawaban.

KENAPA ADA
----------
Korpus `cocok` yang ada dibangun dengan JENDELA GESER atas baris subtitle berurutan:
tiap baris jadi jawaban sekaligus kueri berikutnya. Penyaring `?` memastikan kuerinya
pertanyaan, tapi jawabannya tetap sekadar baris yang kebetulan menyusul. Di film,
pertanyaan sering tidak dijawab baris berikutnya -- potong adegan, penutur sama
melanjutkan, atau tidak ada yang menanggapi.

Diukur 16-17 Sep 2026 oleh DUA anotator independen di sampel yang tidak beririsan:

    user (manusia), 40 soal  : 25,0% soal RUSAK (95% CI 14-40%)
    Claude (buta), 150 soal  : 18,7% soal RUSAK (95% CI 13-26%)

Seperlima ujian tidak punya jawaban yang cocok. Akibatnya bukan cuma angka yang kotor:
di soal rusak, penilai JUJUR mendapat 0% (menandai "tidak ada yang cocok" dihitung salah)
sementara model MENEBAK dan dapat 25-40%. Agregatnya karena itu SISTEMATIS menguntungkan
penebak dan menutupi jarak sebenarnya antara model dan manusia.

XPersona (Lin dkk., arXiv:2003.07568) berbeda secara STRUKTURAL: ia perluasan PersonaChat
ke enam bahasa termasuk Indonesia, dan tiap elemen `dialogue` MEMANG pasangan
[ucapan, tanggapan] dari percakapan sungguhan -- bukan dua baris yang kebetulan
bersebelahan.

    test  (terjemahan MANUSIA) : 3.770 pasangan, 99,4% jawaban unik, berulang>2x 0,3%
    valid (terjemahan MANUSIA) : 3.781 pasangan, 99,6% jawaban unik, berulang>2x 0,3%
    train (terjemahan MESIN)   : 124.122 pasangan, 94,3% unik, berulang>2x 5,5%

Bandingkan: penyaring frekuensi dibuat untuk membuang balasan generik berulang di korpus
subtitle. Di sini masalah itu 0,3%.

DUA PERINGATAN YANG HARUS IKUT DIBACA
--------------------------------------
1. `Id_persona_train_corrected.json` TERJEMAHAN MESIN, dan artefaknya terlihat di sampel
   pertama: "melakukan cheetah mengejar", "sedikit merengek" (kemungkinan 'whittling'),
   "saya menempatkan 6 dalam 100m dasbor" ('dash' -> 'dasbor'). Hanya test dan valid yang
   diterjemahkan manusia. Karena itu VALIDASI diambil dari berkas manusia, TIDAK dari train.
   Ini sejalan dengan temuan Regional Tiny Stories (arXiv:2504.07989): untuk model kecil,
   data sintetis/asli mengalahkan data terjemahan.
2. DOMAINNYA BERBEDA dari korpus subtitle. Angka dari sini TIDAK sebanding dengan run
   subtitle mana pun -- proyek ini sudah mengukur jurang domain +76-115% di matriks bpb.
   Ini eksperimen TERTUTUP SENDIRI: latih di XPersona, uji di XPersona.

DISIPLIN YANG DIPERTAHANKAN DARI KORPUS LAMA
---------------------------------------------
  * Posisi jawaban benar DIACAK. Uji PILIH terdahulu pernah menaruh jawaban benar SELALU
    di posisi pertama, dan terbaca 98% -- yang terukur penyalinan posisi, bukan makna.
  * Pengecoh diambil dari kolam SPLIT YANG SAMA, jadi latih dan validasi tidak saling
    mencemari lewat pengecoh.
  * Kebocoran diperiksa EKSPLISIT: kueri validasi yang muncul di latih dibuang.
  * 3 kandidat, supaya patokan acak 33,3% sama dengan seluruh run sebelumnya.

Pakai: python buat_korpus_xpersona.py
"""
import io
import json
import os
import random
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
SUMBER = os.path.join(DIR, "xpersona")
KELUAR = os.path.abspath(os.path.join(DIR, "..", "data"))
N_KANDIDAT = 3


PLACEHOLDER = re.compile(r"__[A-Z_]+__")


def muat_pasangan(nama):
    """(kueri, jawaban) dari satu berkas XPersona, tanpa pasangan bertoken placeholder.

    PENYARING PLACEHOLDER (18 Sep 2026) -- ditemukan lewat audit mutu buta, bukan dengan
    membaca kode. Saat menilai 80 pasangan campuran tanpa tahu sumbernya, satu pasangan
    kuerinya literal `__DIAM__`. Dihitung: **6,40% korpus latih XPersona kena** (7.941 dari
    124.122), semuanya di sisi KUERI. Itu penanda PersonaChat untuk "belum ada ucapan
    sebelumnya" yang ikut terbawa saat diterjemahkan.

    Akibatnya nyata untuk tugas ini: kueri tanpa isi tidak bisa dicocokkan ke jawaban mana
    pun, jadi 6,4% blok latih mengajari model memetakan MASUKAN KOSONG ke sebuah jawaban --
    persis sinyal yang merusak. Dibuang, bukan diperbaiki: tidak ada cara memulihkan ucapan
    yang memang tidak pernah ada.
    """
    p = os.path.join(SUMBER, nama)
    d = json.load(io.open(p, encoding="utf-8"))
    out = []
    dibuang = 0
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list) and len(t) == 2:
                q, a = t[0].strip(), t[1].strip()
                if not q or not a:
                    continue
                if PLACEHOLDER.search(q) or PLACEHOLDER.search(a):
                    dibuang += 1
                    continue
                out.append((q, a))
    if dibuang:
        print("  %s: %d pasangan dibuang (placeholder __XXX__)" % (nama, dibuang))
    return out


def tulis(path, pasangan, kolam, rnd):
    """Tulis format `cocok`: >> kueri / - kandidat x3 / << nomor jawaban benar."""
    n = 0
    with io.open(path, "w", encoding="utf-8") as f:
        for q, a in pasangan:
            # Pengecoh: ambil dari kolam, ULANGI kalau kebetulan sama dengan jawaban benar.
            pengecoh = []
            tebakan = 0
            while len(pengecoh) < N_KANDIDAT - 1 and tebakan < 50:
                tebakan += 1
                c = rnd.choice(kolam)
                if c != a and c not in pengecoh:
                    pengecoh.append(c)
            if len(pengecoh) < N_KANDIDAT - 1:
                continue
            kand = pengecoh + [a]
            rnd.shuffle(kand)                       # posisi jawaban benar DIACAK
            label = kand.index(a) + 1
            f.write(">> " + q + "\n")
            for k in kand:
                f.write("- " + k + "\n")
            f.write("<< " + str(label) + "\n\n")
            n += 1
    return n


def main():
    rnd = random.Random(2026)

    latih = muat_pasangan("Id_persona_train_corrected.json")
    uji = muat_pasangan("Id_persona_split_test_human_annotated.json")
    print("dibaca : %d pasangan latih (mesin), %d pasangan uji (manusia)"
          % (len(latih), len(uji)))

    # KEBOCORAN -- diperiksa, bukan diasumsikan. Korpus `cocok` lama pernah punya 3,9%
    # pasangan validasi di dalam data latih, dan itu menggelembungkan SETIAP angka ~2 poin
    # sampai ketahuan berhari-hari kemudian.
    q_uji = set(q for q, _ in uji)
    a_uji = set(a for _, a in uji)
    sebelum = len(latih)
    latih = [(q, a) for q, a in latih if q not in q_uji and a not in a_uji]
    print("kebocoran: %d pasangan latih dibuang (%.2f%%) karena kueri/jawabannya ada di uji"
          % (sebelum - len(latih), 100.0 * (sebelum - len(latih)) / sebelum))

    kolam_latih = [a for _, a in latih]
    kolam_uji = [a for _, a in uji]

    p_latih = os.path.join(KELUAR, "train_xpersona.txt")
    # BUKAN "val_xpersona.txt" lagi, dan itu disengaja.
    #
    # Ujian yang dipakai SEMUA angka sejak 18 Sep adalah `data/xpersona_val.bin`, dibuat
    # pukul 10:17. Skrip ini dijalankan ulang pukul 21:09 hari yang sama sesudah filter
    # placeholder ditambahkan. Data latih disaring LEBIH DULU dengan `rnd` yang sama, jadi
    # filter baru menggeser status acak sebelum ujian ditulis -- dan pengecoh ujian ikut
    # diundi ulang. Hasilnya berkas teks yang pasangannya sama tapi labelnya beda di 67,6%
    # blok dari binernya, tanpa satu pun galat. Ketahuan 23 Sep, lima hari kemudian.
    #
    # Nama keluaran diganti supaya menjalankan ulang skrip ini TIDAK PERNAH lagi menulis
    # berkas yang terlihat seperti teks ujian. Teks ujian yang benar dipulihkan dari
    # binernya: data/uji_dariBIN.txt (lihat data_prep/bin_ke_cocok.py).
    #
    # Dan JANGAN membangun ulang xpersona_val.bin dari berkas ini: itu mengganti ujiannya,
    # dan seluruh penggaris (patokan 46,4%, rekor 64,7%) berhenti berlaku.
    p_uji = os.path.join(KELUAR, "val_xpersona_REGENERASI.txt")
    n1 = tulis(p_latih, latih, kolam_latih, rnd)
    n2 = tulis(p_uji, uji, kolam_uji, rnd)
    print("ditulis: %s (%d blok)" % (p_latih, n1))
    print("ditulis: %s (%d blok)" % (p_uji, n2))
    print("")
    print("PERINGATAN: %s BUKAN teks ujian." % os.path.basename(p_uji))
    print("  Pengecohnya diundi ulang dan TIDAK cocok dengan data/xpersona_val.bin.")
    print("  Teks ujian yang benar: data/uji_dariBIN.txt (dari data_prep/bin_ke_cocok.py).")
    print("  Jangan membangun ulang xpersona_val.bin dari berkas ini.")

    # Patokan acak harus persis 1/N_KANDIDAT kalau posisinya benar-benar acak.
    for nama, path in (("latih", p_latih), ("uji", p_uji)):
        isi = io.open(path, encoding="utf-8").read().split("\n\n")
        lab = [b.strip().split("\n")[-1] for b in isi if b.strip()]
        h = {}
        for l in lab:
            h[l] = h.get(l, 0) + 1
        print("  sebaran label %-6s: %s" % (nama, {k: h[k] for k in sorted(h)}))


if __name__ == "__main__":
    main()
