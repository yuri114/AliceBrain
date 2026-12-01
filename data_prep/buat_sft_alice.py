"""Olah data SFT obrolan pengguna <-> Alice dari Colab (30 Sep 2026).

KENAPA ADA
----------
SFT pertama (pasangan dari dialog Colab dua teman) menaikkan nyambung 21 -> 43% (uji bicara v9). Sisa
kesalahannya menumpuk di JENIS pesan yang jarang ada di dialog dua teman: sapaan/pamit, minta doa/saran,
kabar buruk dibalas "seru". Data ini dibangkitkan khusus untuk jenis-jenis itu (colab/gen_colab.py --n-sft,
notebook colab/alicebrain_sft.ipynb).

PENJAGA UJIAN: pesan uji bicara v5 berada di domain yang SAMA. Pasangan yang pesannya MIRIP pesan v5 dibuang:
irisan himpunan kata / kata pesan v5 >= AMBANG (menangkap "Selamat pagi, Alice!" vs "Pagi, Alice!") ATAU
Jaccard >= AMBANG. Jumlah yang dibuang dilaporkan per kategori -- uji v10 tetap bersih, dan kita tahu
seberapa banyak domain uji yang "diambil" dari data latih.

Mode:
  python data_prep/buat_sft_alice.py periksa <berkas_sft.jsonl>   -> lembar buta 100 pasangan acak
                                                                     (data/colab_sft/lembar_pilot.tsv)
  python data_prep/buat_sft_alice.py hasil <lembar_bernilai.tsv>  -> % nyambung / wajar
  python data_prep/buat_sft_alice.py rakit                        -> data/sft_alice_train.tsv, sft_alice_val.tsv
                                                                     (semua data/colab_sft/sft_p*_sft.jsonl)
"""
import collections
import difflib
import glob
import io
import json
import os
import random
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SFT = os.path.join(DATA, "colab_sft")
V5 = os.path.join(DATA, "uji_bicara", "pesan_v5.txt")
AMBANG = 0.5
FRAKSI_VAL = 0.02
MAKS_KATA_BALASAN = 30


# Kata fungsi & sapaan yang tak membawa isi. Tanpa daftar ini, "Selamat malam, Alice." dianggap mirip
# "Selamat pagi, Alice!" dan kerangka "Menurutmu penting nggak sih X?" membuang SEMUA pertanyaan sejenis --
# padahal belajar membalas kerangka itu adalah generalisasi yang sah, bukan kebocoran. Yang dicari: pesan
# yang ISI-nya nyaris sama dengan pesan uji (parafrase dekat).
FUNGSI = set("""alice aku gue gw saya kamu kau lo lu ya yah sih nih dong deh kok lah kah pun ini itu yang di ke
dari buat untuk dan atau sama dengan lagi udah sudah belum baru tadi mau pengen ingin bisa ada nggak ngga gak ga
tidak enggak apa apakah kenapa gimana bagaimana menurutmu menurut kamu banget sekali jadi juga aja saja kalau
kalo tapi terus nya mu ku yuk ayo hai halo hi eh wah oh hmm kira enaknya mending""".split())


# Ejaan santai -> baku, hanya yang sering muncul (supaya "temen ... bales" cocok dengan "teman ... balas").
SANTAI = {"temen": "teman", "bales": "balas", "inget": "ingat", "pake": "pakai", "dipake": "dipakai",
          "emang": "memang", "nyampe": "sampai", "gede": "besar", "cape": "capek", "ngerjain": "mengerjakan",
          "ngantuk": "mengantuk", "seneng": "senang", "abis": "habis", "bener": "benar", "denger": "dengar"}


def _akar(w):
    w = SANTAI.get(w, w)
    for akhir in ("nya", "ku", "mu"):
        if w.endswith(akhir) and len(w) > len(akhir) + 3:
            return w[:-len(akhir)]
    return w


def isi(t):
    """Kata isi berurutan, akhiran -ku/-mu/-nya dipotong ("laptopku" -> "laptop")."""
    return [_akar(w) for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in FUNGSI]


def kata(t):
    return set(isi(t))


AMBANG_HURUF = 0.75


def huruf(t):
    """String KATA ISI saja -- kemiripan huruf kalimat utuh tak bisa membedakan kerangka sama bertopik lain
    ("Menurutmu penting nggak sih olahraga pagi?" vs "...sarapan?" = 0,87) dari parafrase (0,71-0,92)."""
    return " ".join(isi(t))


def mirip_v5(pesan, v5):
    """v5 = daftar (himpunan kata isi, string kata isi). Dua kriteria: (1) Jaccard kata isi >= AMBANG;
    (2) kemiripan huruf string kata isi >= AMBANG_HURUF -- menangkap parafrase dekat beda ejaan/imbuhan
    ("laptop panas dipake lama normal" vs "laptop panas dipakai lama wajar")."""
    k, h = kata(pesan), huruf(pesan)
    for vk, vh in v5:
        if k and vk and len(k & vk) / len(k | vk) >= AMBANG:
            return True
        if not k and not vk:          # sama-sama tanpa kata isi (mis. "Hai Alice!") -> anggap mirip
            return True
        sm = difflib.SequenceMatcher(None, h, vh)
        if sm.real_quick_ratio() >= AMBANG_HURUF and sm.quick_ratio() >= AMBANG_HURUF and sm.ratio() >= AMBANG_HURUF:
            return True
    return False


def baca(pola):
    out = []
    for f in sorted(glob.glob(pola)):
        for b in io.open(f, encoding="utf-8"):
            if b.strip():
                out.append(json.loads(b))
    return out


def periksa(path):
    baris = baca(path)
    pas = [(r["kategori"], p, b) for r in baris for p, b in r["pasangan"]]
    print("panggilan %d | pasangan %d | rata %.1f pasangan/panggilan" % (len(baris), len(pas), len(pas) / max(1, len(baris))))
    print("per kategori:", dict(collections.Counter(k for k, _, _ in pas)))
    sampel = random.Random(3009).sample(pas, min(100, len(pas)))
    os.makedirs(SFT, exist_ok=True)
    with io.open(os.path.join(SFT, "lembar_pilot.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for i, (_, p, b) in enumerate(sampel):
            f.write("%d\t%s\t%s\t\t\n" % (i, p, b))
    print("-> data/colab_sft/lembar_pilot.tsv (%d pasangan acak, kategori TIDAK ditampilkan)" % len(sampel))


def hasil(path):
    n = ny = wa = 0
    for b in io.open(path, encoding="utf-8").read().split("\n")[1:]:
        x = b.split("\t")
        if len(x) >= 5 and x[3].strip() and x[4].strip():
            n += 1; ny += int(x[3]); wa += int(x[4])
    print("dinilai %d | nyambung %.0f%% | wajar %.0f%%" % (n, 100.0 * ny / n, 100.0 * wa / n))


def rakit():
    v5_kata = [(kata(l), huruf(l)) for l in io.open(V5, encoding="utf-8") if l.strip()]
    baris = baca(os.path.join(SFT, "sft_p*_sft.jsonl"))
    random.Random(3010).shuffle(baris)
    n_val = int(len(baris) * FRAKSI_VAL)       # dibagi per PANGGILAN (pasangan satu panggilan sering mirip gaya)
    lihat, buang = set(), collections.Counter()
    tulis = {"val": [], "train": []}
    for i, r in enumerate(baris):
        bagian = "val" if i < n_val else "train"
        for p, b in r["pasangan"]:
            p, b = " ".join(p.split()), " ".join(b.split())
            if "\t" in p or "\t" in b or not p or not b:
                buang["kosong/tab"] += 1; continue
            if len(b.split()) > MAKS_KATA_BALASAN:
                buang["balasan terlalu panjang"] += 1; continue
            kunci = (p.lower(), b.lower())
            if kunci in lihat:
                buang["duplikat"] += 1; continue
            lihat.add(kunci)
            if mirip_v5(p, v5_kata):
                buang["mirip v5 (" + r["kategori"] + ")"] += 1; continue
            tulis[bagian].append((p, b))
    for bagian, isi in tulis.items():
        with io.open(os.path.join(DATA, "sft_alice_%s.tsv" % bagian), "w", encoding="utf-8", newline="\n") as f:
            for p, b in isi:
                f.write("%s\t%s\n" % (p, b))
        print("%s: %d pasangan -> data/sft_alice_%s.tsv" % (bagian, len(isi), bagian))
    print("dibuang:")
    for k, v in sorted(buang.items(), key=lambda x: -x[1]):
        print("  %-40s %d" % (k, v))
    print("Lalu: ./buat_sft.exe data/sft_alice_train.tsv data/vocab_cerita.bpe data/sft_alice_train.bin (dan val)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["periksa"] and len(a) == 2:
        periksa(a[1])
    elif a[:1] == ["hasil"] and len(a) == 2:
        hasil(a[1])
    elif a[:1] == ["rakit"]:
        rakit()
    else:
        print(__doc__)
