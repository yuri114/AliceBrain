"""Split KETIGA: berkas DEV untuk memilih epoch, supaya ujian tidak dipakai memilih.

KENAPA ADA
----------
Sampai 22 Sep 2026 proyek ini cuma punya DUA berkas: latih dan `xpersona_val.bin`. Berkas
kedua itu dipakai untuk dua hal sekaligus -- memantau tiap epoch DAN melaporkan hasil --
dan itu membuat satu keputusan jadi terlarang: memilih epoch terbaik.

Hasil 22 Sep menunjukkan kenapa itu mahal. Batang ppl 17,4 memuncak 62,7% di epoch 3 lalu
turun ke 60,4% di epoch 6; batang ppl 23,9 memuncak 61,6% di epoch 2. Kalau epoch boleh
dipilih, keduanya jauh di atas angka yang dilaporkan. Tapi memilihnya dengan MELIHAT
akurasi berkas yang sama yang dipakai melapor = menyetel pada ujian, dan angkanya berhenti
berarti apa pun.

Jalan keluarnya BUKAN membelah 3.770 soal ujian jadi dua (itu memotong daya uji jadi
separuh di kedua sisi). XPersona punya split `valid` TERPISAH yang juga terjemahan
MANUSIA -- 601.806 byte, setara ukuran `test`, dan belum pernah disentuh proyek ini.

KEBOCORAN -- kenapa ini bagian tersulitnya
------------------------------------------
Pipeline lama HANYA menyaring kebocoran `test` dari data latih. Split `valid` tidak pernah
diperiksa, jadi kemungkinan besar sebagiannya MEMANG ADA di dalam data latih sekarang.

Kalau dibiarkan, akurasi dev akan menggelembung dan epoch yang dipilih akan salah -- dan
gejalanya tidak terlihat, karena angka yang menggelembung tetap terlihat wajar.

Dua jalan, dan yang mahal ditolak:
  (a) buang pasangan bocor dari DATA LATIH -> harus membangun ulang gabungan_train.bin dan
      MELATIH ULANG semuanya. Puluhan jam.
  (b) buang pasangan bocor dari DEV -> data latih utuh, dev jadi lebih kecil tapi BERSIH.

Dipilih (b). Dev tidak perlu besar; ia cuma memilih di antara 6 epoch. Yang wajib dari dev
adalah bersih, bukan banyak.

Dev juga diperiksa terhadap `test`: kalau keduanya beririsan, epoch yang dipilih dev akan
condong ke soal yang sama yang dipakai melapor -- kebocoran seleksi lewat pintu belakang.

Pakai: python buat_dev_xpersona.py
Lalu : ./dump_cocok.exe data/dev_xpersona.txt data/vocab_cerita.bpe data/xpersona_dev.bin
"""
import io
import json
import os
import random
import re

DIR = os.path.dirname(os.path.abspath(__file__))
SUMBER = os.path.join(DIR, "xpersona")
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
GENERASI = os.path.join(DATA, "gen_gabungan.txt")
KELUAR = os.path.join(DATA, "dev_xpersona.txt")
PLACEHOLDER = re.compile(r"__[A-Z_]+__")
N_KANDIDAT = 3


def muat_pasangan(nama):
    d = json.load(io.open(os.path.join(SUMBER, nama), encoding="utf-8"))
    out = []
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list) and len(t) == 2:
                q, a = t[0].strip(), t[1].strip()
                if q and a and not PLACEHOLDER.search(q) and not PLACEHOLDER.search(a):
                    out.append((q, a))
    return out


def muat_teks(path):
    """Baca gen_gabungan.txt (format >> / <<) -- bagian generasi dari data latih."""
    if not os.path.exists(path):
        return []
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split("\n\n"):
        x = [t for t in b.strip().split("\n") if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def tulis(path, pasangan, kolam, rnd):
    """Format `cocok`: >> kueri / - kandidat x3 / << nomor jawaban benar.

    Pengecoh diambil dari kolam DEV sendiri, bukan dari kolam gabungan. Kalau pengecoh
    datang dari sumber lain, gayanya berbeda dan blok bisa diselesaikan dengan mencocokkan
    GAYA, bukan makna -- angkanya naik tanpa model mengerti apa pun.
    """
    n = 0
    with io.open(path, "w", encoding="utf-8") as f:
        for q, a in pasangan:
            pengecoh, tebakan = [], 0
            while len(pengecoh) < N_KANDIDAT - 1 and tebakan < 50:
                tebakan += 1
                c = rnd.choice(kolam)
                if c != a and c not in pengecoh:
                    pengecoh.append(c)
            if len(pengecoh) < N_KANDIDAT - 1:
                continue
            kand = pengecoh + [a]
            rnd.shuffle(kand)
            f.write(">> " + q + "\n")
            for k in kand:
                f.write("- " + k + "\n")
            f.write("<< " + str(kand.index(a) + 1) + "\n\n")
            n += 1
    return n


def main():
    rnd = random.Random(2027)

    dev = muat_pasangan("Id_persona_split_valid_human_annotated.json")
    uji = muat_pasangan("Id_persona_split_test_human_annotated.json")
    latih_xp = muat_pasangan("Id_persona_train_corrected.json")
    latih_gen = muat_teks(GENERASI)
    print("dibaca : dev(valid) %d, uji(test) %d, latih XPersona %d, latih generasi %d"
          % (len(dev), len(uji), len(latih_xp), len(latih_gen)))

    # --- kebocoran dev <- data latih ---
    q_latih = set(q for q, _ in latih_xp) | set(q for q, _ in latih_gen)
    a_latih = set(a for _, a in latih_xp) | set(a for _, a in latih_gen)
    n0 = len(dev)
    dev = [(q, a) for q, a in dev if q not in q_latih and a not in a_latih]
    print("bocor dari LATIH : %d dibuang (%.2f%%) -> %d sisa"
          % (n0 - len(dev), 100.0 * (n0 - len(dev)) / n0, len(dev)))

    # --- kebocoran dev <-> uji ---
    q_uji = set(q for q, _ in uji)
    a_uji = set(a for _, a in uji)
    n1 = len(dev)
    dev = [(q, a) for q, a in dev if q not in q_uji and a not in a_uji]
    print("bocor dari UJI   : %d dibuang (%.2f%%) -> %d sisa"
          % (n1 - len(dev), 100.0 * (n1 - len(dev)) / n1, len(dev)))

    if len(dev) < 500:
        print("")
        print("PERINGATAN: dev cuma %d pasangan. Di n sekecil itu 1 SE sudah ~%.1f poin,"
              % (len(dev), 100.0 * (0.6 * 0.4 / len(dev)) ** 0.5))
        print("jadi memilih epoch darinya sebagian besar akan memilih DERAU.")

    n = tulis(KELUAR, dev, [a for _, a in dev], rnd)
    print("")
    print("ditulis: %s (%d blok)" % (KELUAR, n))

    isi = io.open(KELUAR, encoding="utf-8").read().split("\n\n")
    lab = [b.strip().split("\n")[-1] for b in isi if b.strip()]
    h = {}
    for l in lab:
        h[l] = h.get(l, 0) + 1
    print("  sebaran label: %s  (harus seimbang; patokan acak = 1/%d)"
          % ({k: h[k] for k in sorted(h)}, N_KANDIDAT))


if __name__ == "__main__":
    main()
