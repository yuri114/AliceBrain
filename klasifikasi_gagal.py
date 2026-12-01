"""KLASIFIKASI KEGAGALAN DI DALAM DOMAIN (21 Nov 2026). Tanpa training. Pertanyaan user: apakah korpus percakapan (tanpa
teks pengetahuan) membuat model lemah karena kurang pengetahuan dunia?

DITETAPKAN SEBELUM HASIL (juga di HASIL_EKSPERIMEN.md "KLASIFIKASI KEGAGALAN")
--------------------------------
Butir: 300 balasan sistem terbaik saat ini (sft_k5_d464 + MMI baku, pilihan v41) untuk 300 pesan v41 (bersih, dalam domain).
Claude tak menulis pesan maupun balasan -> panel sah.
Juri: 3 subagen terpisah, buta, masing-masing urutan acak sendiri (seed 1180+j), id kode acak. Satu label per balasan:
  L layak | P salah tangkap (tak perlu pengetahuan khusus) | K pengetahuan dunia salah/kurang | G generik | R rusak
Label panel = suara terbanyak (>= 2 juri sama); tanpa mayoritas = "?" (dilaporkan terpisah).
UKURAN UTAMA: porsi K di antara balasan GAGAL (label P/K/G/R). Ambang ditetapkan:
  K >= 25% kegagalan  -> pengetahuan = hambatan BESAR di domain -> layak uji sistem S (BM25 + fakta) di obrolan domain
  K <  10% kegagalan  -> pengetahuan BUKAN hambatan utama; hambatan = pemahaman (P) / bentuk (G/R)
  di antaranya        -> sedang, dilaporkan apa adanya
Cek user: 10 butir acak (seed 1183) di lembar terpisah; >= 4/10 beda label dgn panel -> panel dicurigai.

Pakai: python klasifikasi_gagal.py buat <folder_juri> [v2] | gabung <folder_juri> [v2]

RUBRIK v2 (21 Nov, sesudah cek user v1: 6/9 beda -> panel v1 dicurigai; dua aturan disetujui user): (1) SOK TAHU = K --
memberi info spesifik yang tak mungkin diketahui pembalas (arah ke tempat tertentu, harga barang yang tak jelas) tetap K
walau terdengar wajar; (2) TIDAK MENANGGAPI INTI = gagal -- balasan meremehkan/mengambang yang tak menanggapi inti pesan
bukan L. Butir & protokol identik v1; urutan & id acak baru (seed 1280+j); validasi di 10 butir BARU (seed 1184, di luar
10 cek v1): >= 4 beda -> panel v2 dicurigai.
"""
import collections
import io
import json
import os
import random
import sys

DIR = os.path.join("data", "uji_bicara")
LABEL = "LPKGR"


def butir():
    v = json.load(io.open(os.path.join(DIR, "calon_v41.json"), encoding="utf-8"))
    pil = [int(x) for x in io.open(os.path.join(DIR, "mmi_v41k5_pilih.txt")).read().split()]
    return [(v["pesan"][i], v["calon"]["k5"][i][pil[i]]) for i in range(len(pil))]


def _p(versi):
    s = "2" if versi == "v2" else ""
    return s, os.path.join(DIR, "gagal%s_v41_kunci.json" % s)


def buat(folder, versi=""):
    s, KUNCI = _p(versi)
    b = butir()
    os.makedirs(folder, exist_ok=True)
    kunci = {}
    for j in (1, 2, 3):
        r = random.Random((1280 if s else 1180) + j)
        urut = list(range(len(b)))
        r.shuffle(urut)
        kode = r.sample(range(10000, 99999), len(b))
        with io.open(os.path.join(folder, "gagal%s_j%d.tsv" % (s, j)), "w", encoding="utf-8", newline="\n") as f:
            f.write("id\tpesan\tbalasan\n")
            for k, i in zip(kode, urut):
                f.write("%d\t%s\t%s\n" % (k, b[i][0], b[i][1]))
                kunci["%d|%d" % (j, k)] = i
    json.dump(kunci, io.open(KUNCI, "w"))
    cek1 = sorted(random.Random(1183).sample(range(len(b)), 10))
    cek = sorted(random.Random(1184).sample([i for i in range(len(b)) if i not in cek1], 10)) if s else cek1
    with io.open(os.path.join(DIR, "cek_gagal%s_user.tsv" % s), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tpesan\tbalasan\tlabel(L/P/K/G/R)\n")
        for i in cek:
            f.write("%d\t%s\t%s\t\n" % (i, b[i][0], b[i][1]))
    print("%d butir x 3 juri -> %s; cek user: %s" % (len(b), folder, cek))


def gabung(folder, versi=""):
    s, KUNCI = _p(versi)
    b = butir()
    kunci = json.load(io.open(KUNCI))
    lab = collections.defaultdict(dict)
    for j in (1, 2, 3):
        for l in io.open(os.path.join(folder, "gagal%s_j%d_hasil.tsv" % (s, j)), encoding="utf-8-sig").read().split("\n")[1:]:
            x = l.strip().split("\t")
            if len(x) >= 2 and x[0].strip().isdigit():
                lab[kunci["%d|%s" % (j, x[0].strip())]][j] = x[1].strip().upper()[:1]
    assert all(len(lab[i]) == 3 for i in range(len(b))), "hasil juri belum lengkap"
    panel = {}
    for i in range(len(b)):
        c = collections.Counter(lab[i].values()).most_common()
        panel[i] = c[0][0] if c[0][1] >= 2 and c[0][0] in LABEL else "?"
    n = collections.Counter(panel.values())
    gagal = sum(n[x] for x in "PKGR")
    print("label panel (300): %s" % dict(n))
    for x, nama in (("P", "salah tangkap"), ("K", "pengetahuan"), ("G", "generik"), ("R", "rusak")):
        print("  %s %-14s %3d = %4.1f%% dari %d kegagalan" % (x, nama, n[x], 100 * n[x] / max(gagal, 1), gagal))
    sepakat = sum(1 for i in range(len(b)) if len(set(lab[i].values())) == 1)
    print("  ketiga juri sepakat penuh: %d/300; tanpa mayoritas: %d" % (sepakat, n["?"]))
    for j in (1, 2, 3):
        print("  juri %d: %s" % (j, dict(collections.Counter(lab[i][j] for i in range(len(b))))))
    pk = n["K"] / max(gagal, 1)
    print("VONIS (ambang pra-registrasi): K %.1f%% kegagalan -> %s" % (
        100 * pk, "HAMBATAN BESAR (>= 25%)" if pk >= 0.25 else ("BUKAN hambatan utama (< 10%)" if pk < 0.10 else "SEDANG")))
    json.dump({"panel": panel, "juri": {i: lab[i] for i in lab}}, io.open(os.path.join(DIR, "gagal%s_v41_panel.json" % s), "w"))
    p = os.path.join(DIR, "cek_gagal%s_user.tsv" % s)
    u = {}
    for l in io.open(p, encoding="utf-8-sig").read().split("\n")[1:]:
        x = l.split("\t")
        if len(x) >= 4 and x[3].strip():
            u[int(x[0])] = x[3].strip().upper()[:1]
    if u:
        beda = sum(1 for i in u if u[i] != panel[i])
        print("  CEK USER: %d butir, beda label %d -> %s" % (len(u), beda, "PANEL DICURIGAI" if beda >= 4 else "panel dipercaya"))
        for i in sorted(u):
            print("    %3d user %s | panel %s | juri %s" % (i, u[i], panel[i], "".join(lab[i][j] for j in (1, 2, 3))))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"buat": buat, "gabung": gabung}.get(a[0] if a else "", lambda *_: print(__doc__))(*a[1:])
