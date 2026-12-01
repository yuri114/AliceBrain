"""Siapkan data DPO untuk latih_dpo_gpu.exe (22 Nov 2026).

Masukan : JSONL {"pesan", "menang", "kalah"} (satu pasangan preferensi per baris).
Keluaran: <awalan>_{latih,val}_{menang,kalah}.{tsv,bin} SEJAJAR + skor acuan <awalan>_{latih,val}_{menang,kalah}_ref.txt
          (skor_sft_gpu.exe dgn model ACUAN = model awal DPO). Pasangan yang salah satu sisinya tak muat jendela (buat_sft
          melewatinya) DIBUANG dari kedua sisi supaya tetap sejajar.
Pembagian val: menurut PESAN (pesan yang sama tak pernah di latih & val), porsi --val, seed --seed.

Pakai: python data_prep/buat_dpo.py <pasangan.jsonl> <awalan_keluar> <ckpt_acuan> [--val 0.1] [--seed 1500]
"""
import argparse
import io
import json
import os
import random
import subprocess
import sys


def bersih(t):
    return t.replace("\t", " ").replace("\n", " ").strip()


def bangun(rows, awalan, ckpt):
    for sisi in ("menang", "kalah"):
        with io.open("%s_%s.tsv" % (awalan, sisi), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write("%s\t%s\n" % (r["pesan"], r[sisi]))
    lewat = set()
    for sisi in ("menang", "kalah"):
        t = "%s_%s" % (awalan, sisi)
        subprocess.run(["./buat_sft.exe", t + ".tsv", "data/vocab_cerita.bpe", t + ".bin", t + "_lewat.txt"],
                       check=True, capture_output=True)
        lewat |= {int(x) for x in io.open(t + "_lewat.txt").read().split()}
    if lewat:
        return bangun([r for i, r in enumerate(rows) if i not in lewat], awalan, ckpt)
    for sisi in ("menang", "kalah"):
        t = "%s_%s" % (awalan, sisi)
        r = subprocess.run(["./skor_sft_gpu.exe", ckpt, t + ".bin", t + "_ref.txt"], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stdout + r.stderr)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("masukan"); p.add_argument("awalan"); p.add_argument("ckpt")
    p.add_argument("--val", type=float, default=0.1); p.add_argument("--seed", type=int, default=1500)
    a = p.parse_args()
    rows = []
    for l in io.open(a.masukan, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            r = {k: bersih(x[k]) for k in ("pesan", "menang", "kalah")}
            if all(r.values()) and r["menang"] != r["kalah"]:
                rows.append(r)
    pesan = sorted({r["pesan"] for r in rows})
    val = set(random.Random(a.seed).sample(pesan, max(1, int(len(pesan) * a.val))))
    os.makedirs(os.path.dirname(a.awalan) or ".", exist_ok=True)
    n_l = bangun([r for r in rows if r["pesan"] not in val], a.awalan + "_latih", a.ckpt)
    n_v = bangun([r for r in rows if r["pesan"] in val], a.awalan + "_val", a.ckpt)
    print("pasangan masuk %d | latih %d, val %d (pesan val %d dari %d) | acuan %s" % (len(rows), n_l, n_v, len(val), len(pesan), a.ckpt))


if __name__ == "__main__":
    main()
