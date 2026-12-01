"""Periksa mutu data fakta berparafrase dari Colab (10 Nov 2026).

Lembar buta 60 fakta acak: kolom benar(1/0) = jawabannya fakta yang benar; sah(1/0) = keenam pertanyaan memang dijawab oleh
jawaban itu. Juga melaporkan berapa fakta yang menyentuh pesan uji v10 (irisan >= 2 kata isi) -- uji v10 tetap dihitung, tapi
butir yang bocor dipisahkan saat analisis.

Pakai: python data_prep/periksa_fakta.py periksa <berkas_fakta.jsonl>
       python data_prep/periksa_fakta.py hasil <lembar_bernilai.tsv>
"""
import io
import json
import os
import random
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from buat_sft_alice import isi

DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
LEMBAR = os.path.join(DATA, "colab_fakta", "lembar_mutu_fakta.tsv")


def periksa(path):
    fakta = []
    for b in io.open(path, encoding="utf-8"):
        d = json.loads(b)
        fakta += [dict(f, topik=d["topik"]) for f in d["fakta"]]
    n_tanya = sum(len(f["tanya"]) for f in fakta)
    print("%d fakta, %d pertanyaan (rata %.1f per fakta), %d subjek" % (
        len(fakta), n_tanya, n_tanya / max(1, len(fakta)), len({f["topik"] for f in fakta})))
    v10 = [set(isi(l)) for l in io.open(os.path.join(DATA, "uji_bicara", "pesan_v10.txt"), encoding="utf-8") if l.strip()]
    sentuh = sum(1 for f in fakta if any(len(set(isi(q)) & u) >= 2 for q in f["tanya"] for u in v10))
    print("fakta yang menyentuh pesan v10 (irisan >= 2 kata isi): %d (%.1f%%)" % (sentuh, 100.0 * sentuh / max(1, len(fakta))))
    jaw = [f["jawab"].lower() for f in fakta]
    print("jawaban kembar persis: %d" % (len(jaw) - len(set(jaw))))
    with io.open(LEMBAR, "w", encoding="utf-8", newline="\n") as o:
        o.write("id\tjawab\ttanya\tbenar(1/0)\tsah(1/0)\n")
        for i, f in enumerate(random.Random(1316).sample(fakta, min(60, len(fakta)))):
            o.write("%d\t%s\t%s\t\t\n" % (i, f["jawab"], " | ".join(f["tanya"])))
    print("lembar: %s" % LEMBAR)


def hasil(path):
    n = b = s = 0
    for l in io.open(path, encoding="utf-8").read().split("\n")[1:]:
        x = l.split("\t")
        if len(x) >= 5 and x[3].strip():
            n += 1
            b += int(x[3])
            s += int(x[4])
    print("%d dinilai: benar %.1f%%, pertanyaan sah %.1f%%" % (n, 100.0 * b / n, 100.0 * s / n))


if __name__ == "__main__":
    {"periksa": periksa, "hasil": hasil}[sys.argv[1]](sys.argv[2])
