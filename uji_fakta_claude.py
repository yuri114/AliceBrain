"""Pilot data PENGETAHUAN tulisan Claude (12 Nov 2026, lanjutan uji dosis 9 Nov).

KENAPA ADA
----------
Uji dosis: model 9 jt bisa mengingat fakta di pertanyaan baru kalau fakta itu dilatih lewat banyak parafrase. Pilot Colab
(Sahabat-AI) gagal di mutu fakta (benar 75% lalu 68%), jadi faktanya ditulis Claude: data/fakta_claude/*.tsv (309 fakta,
kunci + jawaban + 6 pertanyaan). 50 fakta menjawab 50 pesan v10 "tercakup" dgn kalimat lain; 50 pesan v10 lain sengaja tak
ditulis (kontrol). Belahan diacak SEBELUM fakta ditulis: data/uji_bicara/pesan_v10_belah.json.

RANCANGAN
  Tiap fakta: 1 pertanyaan acak (seed 1317) disisihkan sebagai DEV, 5 sisanya dilatih. Pertanyaan yang terlalu mirip pesan v10
  (Jaccard kata isi >= 0,6) dan pertanyaan kembar lintas fakta dibuang dari latih.
  SFT lanjutan dari sft_k4_d464: pasangan fakta x4 + 60.000 sampel k4 (~9% fakta), lr 2e-4, 4 epoch (~80 kali lihat per fakta).
  Uji dosis memakai lr 3e-4 + campuran kecil dan merusak held-out +0,30 -- di sini campuran 7,5x lebih besar, lr lebih kecil.
DITETAPKAN SEBELUM TRAINING
  PILIH EPOCH (dev, bukan uji): % calon dev memuat >= 2 kata khas jawaban tertinggi di antara epoch dgn val `baru` <= 2,0555 + 0,03; kalau
  tak ada yang memenuhi, epoch 1. Lalu uji v30 SEKALI dgn checkpoint itu.
  UTAMA v30: nyambung M_p lawan M_b di 50 pesan v10 TERCAKUP. Kedua: A; 50 pesan TAK TERCAKUP (harapan: seri); kontrol 100 pesan
  bukan "kenapa" (M) tak boleh turun; wajar. Tafsir: tercakup naik & tak tercakup seri & kontrol aman -> data pengetahuan
  berparafrase = tuas "kenapa"; tercakup seri -> paparan di campuran besar tak cukup, atau ingat 53% di uji dosis tak terbawa ke
  dekode biasa.

Pakai: python uji_fakta_claude.py siapkan | pilih
"""
import collections
import glob
import io
import json
import os
import random
import re
import sys

sys.path.insert(0, "data_prep")
import pilih_mmi as pm
import uji_bicara as u
from buat_sft_alice import isi

DIR = os.path.join("data", "fakta_claude")
DEV = os.path.join(DIR, "dev.json")
ULANG = 4
N_K4 = 60000
VAL_DASAR = 2.0555
TOLERANSI = 0.03
N_EPOCH = 4
AWALAN = "sft_pengetahuan_d464"
UMUM = set("""dalam lalu lewat adalah sangat hampir biasa bahan kecil proses misal misalnya sehingga supaya tetapi bagian
tertentu terhadap berbeda beberapa lebih kurang sekali menjadi membuat makanya justru""".split())


def baca():
    """Kolom pertama berkas = LABEL topik. Kata khas untuk ukuran dev dibuat otomatis (lihat di bawah)."""
    out = []
    for f in sorted(glob.glob(os.path.join(DIR, "fakta_*.tsv"))):
        for b in io.open(f, encoding="utf-8"):
            if b.strip():
                k, j, t = b.rstrip("\n").split("\t")
                out.append({"berkas": os.path.basename(f), "label": k, "jawab": j, "tanya": t.split("|")})
    # Kata KHAS jawaban: kata isi yang tak ada di pertanyaan fakta itu dan tak lazim di obrolan (muncul di < 1% dari 300 rb
    # pasangan pertama sft_k4_train, < 1%) dan bukan kata sambung umum. Ukuran dev: calon memuat >= 2 kata khas (atau semua, kalau cuma ada 1).
    df = collections.Counter()
    with io.open("data/sft_k4_train.tsv", encoding="utf-8", errors="replace") as f:
        for n, b in enumerate(f):
            if n >= 300000:
                break
            df.update(set(re.findall(r"[a-z]+", b.lower())))
    for x in out:
        di_tanya = {w for t in x["tanya"] for w in re.findall(r"[a-z]+", t.lower())}
        x["khas"] = sorted({w for w in isi(x["jawab"]) if w not in di_tanya and len(w) >= 4 and df[w] < 3000 and w not in UMUM})
        x["kunci"] = "|".join(x["khas"]) if x["khas"] else None
    return out


def jaccard(a, b):
    a, b = set(isi(a)), set(isi(b))
    return len(a & b) / max(1, len(a | b))


def siapkan():
    fakta = baca()
    v10 = [l.strip() for l in io.open("data/uji_bicara/pesan_v10.txt", encoding="utf-8") if l.strip()]
    belah = json.load(io.open("data/uji_bicara/pesan_v10_belah.json", encoding="utf-8"))
    kontrol = [v10[i] for i in belah["tak_tercakup"]]
    print("%d fakta dari %d berkas" % (len(fakta), len({f["berkas"] for f in fakta})))
    tanpa = [f["label"] for f in fakta if not f["kunci"]]
    print("fakta tanpa kunci (tak masuk dev): %d %s" % (len(tanpa), tanpa))
    # Laporan kebocoran ke pesan kontrol (irisan >= 2 kata isi) -- untuk diperiksa tangan, bukan dibuang otomatis.
    print("\nfakta yang berbagi >= 2 kata isi dgn pesan TAK TERCAKUP (periksa tangan):")
    for f in fakta:
        teks = [f["jawab"]] + f["tanya"]
        for k in kontrol:
            ik = set(isi(k))
            if any(len(set(isi(t)) & ik) >= 2 for t in teks):
                print("  [%s] %s  <->  %s" % (f["label"], f["tanya"][0], k))
    rnd = random.Random(1317)
    seen = collections.Counter(t.lower().strip(" ?") for f in fakta for t in f["tanya"])
    latih, dev, buang = [], [], collections.Counter()
    for i, f in enumerate(fakta):
        j_dev = rnd.randrange(len(f["tanya"]))
        if f["kunci"]:
            dev.append({"i": i, "kunci": f["kunci"], "tanya": f["tanya"][j_dev], "jawab": f["jawab"]})
        for j, t in enumerate(f["tanya"]):
            if j == j_dev:
                continue
            if any(jaccard(t, v) >= 0.6 for v in v10):
                buang["mirip v10"] += 1
            elif seen[t.lower().strip(" ?")] > 1:
                buang["kembar"] += 1
            else:
                latih.append((t, f["jawab"]))
    print("\npasangan latih %d, dev %d, dibuang %s" % (len(latih), len(dev), dict(buang)))
    k4 = [l.rstrip("\n").split("\t")[:2] for l in io.open("data/sft_k4_train.tsv", encoding="utf-8", errors="replace") if "\t" in l]
    baris = latih * ULANG + [tuple(p) for p in random.Random(3014).sample(k4, N_K4)]
    random.Random(3015).shuffle(baris)
    with io.open("data/sft_pengetahuan.tsv", "w", encoding="utf-8", newline="\n") as o:
        o.writelines("%s\t%s\n" % x for x in baris)
    json.dump(dev, io.open(DEV, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("data/sft_pengetahuan.tsv: %d pasangan (fakta %d x%d = %.1f%%) | dev -> %s" % (
        len(baris), len(latih), ULANG, 100.0 * len(latih) * ULANG / len(baris), DEV))


def val_per_epoch(log):
    out = {}
    awal = open(log, "rb").read(2)
    enc = "utf-16" if awal in (b"\xff\xfe", b"\xfe\xff") else "utf-8"  # `>>` di PowerShell 5.1 menulis UTF-16
    for b in io.open(log, encoding=enc, errors="replace"):
        m = re.match(r"epoch\s+(\d+) -> .*val loss balasan=([\d.]+)", b)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def kena(kunci, teks):
    khas = kunci.split("|")
    ada = set(isi(teks or ""))
    return sum(1 for w in khas if w in ada) >= min(2, len(khas))


def recall_dev(ckpt, dev):
    cs = u.bangkitkan_banyak([(ckpt, d["tanya"], 0.6, 0.8, 8000 + pm.N_CALON * k + j)
                              for k, d in enumerate(dev) for j in range(pm.N_CALON)])
    n = sum(1 for k, d in enumerate(dev) for j in range(pm.N_CALON) if kena(d["kunci"], cs[k * pm.N_CALON + j]))
    return 100.0 * n / (len(dev) * pm.N_CALON)


def pilih():
    dev = json.load(io.open(DEV, encoding="utf-8"))
    val = val_per_epoch("log_sft_pengetahuan_d464.txt")
    print("dev: %d pertanyaan yang tak pernah dilatih" % len(dev))
    print("  lama   recall kata kunci %5.1f%%  val baru %.4f" % (recall_dev("checkpoints/sft_k4_d464.bin", dev), VAL_DASAR))
    hasil = []
    for e in range(1, N_EPOCH + 1):
        r = recall_dev("checkpoints/%s_ep%d.bin" % (AWALAN, e), dev)
        hasil.append((e, r, val[e]))
        print("  ep%d    recall kata kunci %5.1f%%  val baru %.4f" % (e, r, val[e]))
    layak = [h for h in hasil if h[2] <= VAL_DASAR + TOLERANSI]
    e = max(layak, key=lambda h: h[1])[0] if layak else 1
    ck = "checkpoints/%s_ep%d.bin" % (AWALAN, e)
    print("TERPILIH: %s (%s)" % (ck, "aturan dev" if layak else "tak ada epoch dalam toleransi -> ep1"))
    io.open(os.path.join(DIR, "terpilih.txt"), "w").write(ck)


def recall_pt(cks=None):
    """V31 (pengetahuan di pretraining): recall kata khas di DEV (pertanyaan tak pernah dilatih) per kelompok berkas, untuk
    model dasar & SFT kedua lengan. Diagnostik, bukan ukuran utama (utama = uji bicara v31).
    V32: `python uji_fakta_claude.py recall_pt <ckpt> ...` = checkpoint pilihan (tanpa argumen = 4 checkpoint v31).
    Label "06-16 baru" = berkas 06 ke atas (06-34)."""
    dev = json.load(io.open(os.path.join(DIR, "dev_pt.json"), encoding="utf-8"))
    kel = {"01 v10": lambda b: b.startswith("fakta_01"), "02-05 lama": lambda b: "02" <= b[6:8] <= "05",
           "06-16 baru": lambda b: b[6:8] >= "06"}
    for ck in cks or ("checkpoints/audit_k4_d464.bin", "checkpoints/pengetahuan_pt_d464.bin",
                      "checkpoints/sft_audit_k4_d464.bin", "checkpoints/sft_pengetahuan_pt_d464.bin"):
        cs = u.bangkitkan_banyak([(ck, d["tanya"], 0.6, 0.8, 8000 + pm.N_CALON * k + j)
                                  for k, d in enumerate(dev) for j in range(pm.N_CALON)])
        teks = []
        for nama, f in kel.items():
            ii = [k for k, d in enumerate(dev) if f(d["berkas"])]
            n = sum(1 for k in ii for j in range(pm.N_CALON) if kena(dev[k]["kunci"], cs[k * pm.N_CALON + j]))
            teks.append("%s %5.1f%% (n=%d)" % (nama, 100.0 * n / (len(ii) * pm.N_CALON), len(ii)))
        print("  %-42s %s" % (ck, " | ".join(teks)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "recall_pt":
        recall_pt(sys.argv[2:] or None)
    else:
        {"siapkan": siapkan, "pilih": pilih}[sys.argv[1]]()
