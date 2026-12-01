"""LANGKAH 0 -- PLAFON KOLAM DI DALAM DOMAIN (21 Nov 2026). Tanpa training. Permintaan user: cari solusi salah tangkap.

PERTANYAAN: model TIDAK BISA menghasilkan balasan yang memahami pesan, atau BISA tapi gagal MEMILIHnya?

DITETAPKAN SEBELUM HASIL (juga di HASIL_EKSPERIMEN.md "LANGKAH 0")
--------------------------------
Butir: 60 pesan v41 diundi (seed 1190) x 8 calon sft_k5_d464 (calon_v41.json, kolam yg sama dgn v41/v42). Calon identik
dalam satu pesan dinilai sekali. Claude tak menulis pesan/balasan -> panel sah.
Juri: rubrik klasifikasi v2 (tervalidasi 21 Nov), 3 subagen, butir diacak lintas pesan (tak berdampingan), lembar dibagi
2 bagian per juri, id kode acak. Label panel = mayoritas >= 2.
UKURAN: ORAKEL = % pesan dgn >= 1 calon L. Pembanding di 60 pesan yang sama (label dari lembar ini juga): MMI (pilihan
v41), calon pertama, rata porsi L per calon.
TAFSIR:
  ORAKEL >= 70%  -> model sering BISA; hambatan utama = PEMILIHAN/konsistensi -> keluarga solusi sisi-pemilihan (DPO dsb.)
  ORAKEL <= 40%  -> model jarang bisa; hambatan = PEMAHAMAN di pembelajaran -> data kembar / langkah "inti dulu"
  di antaranya   -> keduanya; dilaporkan apa adanya
Cek user 10 butir acak (seed 1192): >= 4 beda -> panel dicurigai.

Pakai: python ukur_kolam_domain.py buat <folder_juri> | gabung <folder_juri>
"""
import collections
import io
import json
import os
import random
import sys

DIR = os.path.join("data", "uji_bicara")
KUNCI = os.path.join(DIR, "kolam0_kunci.json")


def data():
    v = json.load(io.open(os.path.join(DIR, "calon_v41.json"), encoding="utf-8"))
    pil = [int(x) for x in io.open(os.path.join(DIR, "mmi_v41k5_pilih.txt")).read().split()]
    pesan = sorted(random.Random(1190).sample(range(len(v["pesan"])), 60))
    butir = {}      # (i, teks) -> indeks butir unik
    for i in pesan:
        for c in v["calon"]["k5"][i]:
            butir.setdefault((i, c), len(butir))
    return v, pil, pesan, butir


def buat(folder):
    v, _, pesan, butir = data()
    daftar = sorted(butir, key=butir.get)
    os.makedirs(folder, exist_ok=True)
    kunci = {}
    for j in (1, 2, 3):
        r = random.Random(1390 + j)
        urut = list(range(len(daftar)))
        r.shuffle(urut)
        kode = r.sample(range(10000, 99999), len(daftar))
        separuh = (len(urut) + 1) // 2
        for bag, potong in ((1, urut[:separuh]), (2, urut[separuh:])):
            with io.open(os.path.join(folder, "kolam0_j%d_b%d.tsv" % (j, bag)), "w", encoding="utf-8", newline="\n") as f:
                f.write("id\tpesan\tbalasan\n")
                for u in potong:
                    i, c = daftar[u]
                    f.write("%d\t%s\t%s\n" % (kode[u], v["pesan"][i], c))
                    kunci["%d|%d" % (j, kode[u])] = u
    json.dump(kunci, io.open(KUNCI, "w"))
    cek = sorted(random.Random(1192).sample(range(len(daftar)), 10))
    with io.open(os.path.join(DIR, "cek_kolam0_user.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tpesan\tbalasan\tlabel(L/P/K/G/R)\n")
        for u in cek:
            i, c = daftar[u]
            f.write("%d\t%s\t%s\t\n" % (u, v["pesan"][i], c))
    print("%d pesan, %d butir unik (dari %d calon) x 3 juri x 2 bagian -> %s; cek user: %s" % (
        len(pesan), len(daftar), 8 * len(pesan), folder, cek))


def gabung(folder):
    v, pil, pesan, butir = data()
    daftar = sorted(butir, key=butir.get)
    kunci = json.load(io.open(KUNCI))
    lab = collections.defaultdict(dict)
    for j in (1, 2, 3):
        for bag in (1, 2):
            for l in io.open(os.path.join(folder, "kolam0_j%d_b%d_hasil.tsv" % (j, bag)), encoding="utf-8-sig").read().split("\n")[1:]:
                x = l.strip().split("\t")
                if len(x) >= 2 and x[0].strip().isdigit():
                    lab[kunci["%d|%s" % (j, x[0].strip())]][j] = x[1].strip().upper()[:1]
    assert all(len(lab[u]) == 3 for u in range(len(daftar))), "hasil juri belum lengkap"
    panel = {}
    for u in range(len(daftar)):
        c = collections.Counter(lab[u].values()).most_common()
        panel[u] = c[0][0] if c[0][1] >= 2 else "?"
    L = lambda i, c: panel[butir[(i, c)]] == "L"
    cal = v["calon"]["k5"]
    orakel = sum(any(L(i, c) for c in cal[i]) for i in pesan)
    mmi = sum(L(i, cal[i][pil[i]]) for i in pesan)
    pertama = sum(L(i, cal[i][0]) for i in pesan)
    rata = sum(sum(L(i, c) for c in cal[i]) / 8 for i in pesan) / len(pesan)
    jml = collections.Counter(sum(L(i, c) for c in cal[i]) for i in pesan)
    print("label butir unik: %s | sepakat penuh %d/%d" % (dict(collections.Counter(panel.values())),
                                                          sum(1 for u in lab if len(set(lab[u].values())) == 1), len(daftar)))
    print("ORAKEL (>= 1 calon L)   %2d/60 = %.0f%%" % (orakel, 100 * orakel / 60))
    print("MMI (pilihan v41)       %2d/60 = %.0f%%" % (mmi, 100 * mmi / 60))
    print("calon pertama           %2d/60 = %.0f%%" % (pertama, 100 * pertama / 60))
    print("rata porsi L per calon  %.0f%%" % (100 * rata))
    print("sebaran jumlah calon L per pesan: %s" % dict(sorted(jml.items())))
    o = orakel / 60
    print("VONIS (ambang pra-registrasi): %s" % ("SISI PEMILIHAN (>= 70%)" if o >= 0.70 else
                                                  ("SISI PEMAHAMAN (<= 40%)" if o <= 0.40 else "KEDUANYA (40-70%)")))
    json.dump({"panel": panel, "juri": {u: lab[u] for u in lab}}, io.open(os.path.join(DIR, "kolam0_panel.json"), "w"))
    u_ = {}
    for l in io.open(os.path.join(DIR, "cek_kolam0_user.tsv"), encoding="utf-8-sig").read().split("\n")[1:]:
        x = l.split("\t")
        if len(x) >= 4 and x[3].strip():
            u_[int(x[0])] = x[3].strip().upper()[:1]
    if u_:
        beda = sum(1 for u in u_ if u_[u] != panel[u])
        print("CEK USER: %d butir, beda %d -> %s" % (len(u_), beda, "PANEL DICURIGAI" if beda >= 4 else "panel dipercaya"))
        for u in sorted(u_):
            print("  %4d user %s | panel %s | juri %s" % (u, u_[u], panel[u], "".join(lab[u][j] for j in (1, 2, 3))))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"buat": buat, "gabung": gabung}.get(a[0] if a else "", lambda *_: print(__doc__))(*a[1:])
