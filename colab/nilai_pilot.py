"""Penilaian BUTA pilot Colab: tiga model dicampur dalam satu lembar, nama model disembunyikan.

DIALOG : pasangan berurutan (giliran i -> i+1) diambil acak dari tiap model; dinilai
         nyambung (1/0) & wajar (1/0) -- kriteria sama dengan uji bicara.
MAKNA  : butir lolos `hasilkan_makna.saring` + tak mirip uji struktur; pasangan (S,P), (S,K),
         (S,K2) diacak, dinilai "sama makna?" Y/T -- sama dengan gerbang batch Claude.
Selain mutu, dilaporkan HASIL per model (butir lolos saring per panggilan), karena model yang
bagus tapi banyak ditolak lebih mahal per butir.

Pakai: python colab/nilai_pilot.py lembar     -> data/colab_pilot/lembar_{dialog,makna}.tsv + kunci
       python colab/nilai_pilot.py hasil      (sesudah kolom nilai diisi)
"""
import collections
import io
import json
import os
import random
import sys

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
os.chdir(AKAR)
import hasilkan_makna as hm  # noqa: E402

DIR = os.path.join("data", "colab_pilot")
MODEL = ["sahabatai9b", "gemma2_9b", "qwen25_7b"]
N_DIALOG = 25        # pasangan per model
N_MAKNA = 12         # butir per model (3 per kategori)
SEED = 2709


def muat_dialog(m):
    return [json.loads(l)["giliran"] for l in io.open(os.path.join(DIR, m + "_dialog.jsonl"), encoding="utf-8")]


def muat_makna(m):
    struktur = []
    for b in io.open(hm.STRUKTUR, encoding="utf-8").read().splitlines()[1:]:
        struktur += b.split("\t")[1:]
    semua, lolos, tolak = 0, [], collections.Counter()
    for b in io.open(os.path.join(DIR, m + "_makna.tsv"), encoding="utf-8").read().splitlines():
        x = b.split("\t")
        if len(x) != 5:
            continue
        semua += 1
        alasan = hm.saring(*x[1:])
        if not alasan and max(hm.jac(y, u) for y in x[1:] for u in struktur) >= 0.7:
            alasan = "mirip_uji_struktur"
        if alasan:
            tolak[alasan] += 1
        else:
            lolos.append(tuple(x))
    return semua, lolos, tolak


def lembar():
    rnd = random.Random(SEED)
    baris_d, kunci_d = [], []
    for m in MODEL:
        pas = [(c[i], c[i + 1]) for c in muat_dialog(m) for i in range(len(c) - 1)]
        for q, r in rnd.sample(pas, min(N_DIALOG, len(pas))):
            baris_d.append((q, r))
            kunci_d.append(m)
    urut = list(range(len(baris_d)))
    rnd.shuffle(urut)
    with io.open(os.path.join(DIR, "lembar_dialog.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, i in enumerate(urut):
            f.write("%d\t%s\t%s\t\t\n" % (n, baris_d[i][0], baris_d[i][1]))
    kunci = {"dialog": [kunci_d[i] for i in urut]}

    baris_m, kunci_m = [], []
    for m in MODEL:
        semua, lolos, tolak = muat_makna(m)
        per = collections.defaultdict(list)
        for b in lolos:
            per[b[0]].append(b)
        for k in sorted(per):
            for kat, s, p, kk, k2 in rnd.sample(per[k], min(N_MAKNA // 4, len(per[k]))):
                for peran, x in (("P", p), ("K", kk), ("K2", k2)):
                    baris_m.append((s, x))
                    kunci_m.append((m, kat, peran, s))
    urut = list(range(len(baris_m)))
    rnd.shuffle(urut)
    with io.open(os.path.join(DIR, "lembar_makna.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tA\tB\tsama_makna(Y/T)\n")
        for n, i in enumerate(urut):
            f.write("%d\t%s\t%s\t\n" % (n, baris_m[i][0], baris_m[i][1]))
    kunci["makna"] = [kunci_m[i] for i in urut]
    json.dump(kunci, io.open(os.path.join(DIR, "kunci_JANGAN_DIBUKA.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("lembar dialog: %d pasangan | lembar makna: %d pasangan" % (len(baris_d), len(baris_m)))


def hasil():
    kunci = json.load(io.open(os.path.join(DIR, "kunci_JANGAN_DIBUKA.json"), encoding="utf-8"))
    nd = [l.split("\t") for l in io.open(os.path.join(DIR, "lembar_dialog_diisi.tsv"),
                                         encoding="utf-8").read().splitlines()[1:] if l.strip()]
    per = collections.defaultdict(lambda: [0, 0, 0])
    for m, x in zip(kunci["dialog"], nd):
        per[m][0] += int(x[3])
        per[m][1] += int(x[4])
        per[m][2] += 1
    print("DIALOG (pasangan berurutan dari percakapan model; manusia XPersona ~76-80% nyambung):")
    for m in MODEL:
        a, b, n = per[m]
        print("  %-12s nyambung %5.1f%%  wajar %5.1f%%  (n=%d)" % (m, 100.0 * a / n, 100.0 * b / n, n))

    nm = [l.split("\t")[-1].strip().upper() for l in io.open(
        os.path.join(DIR, "lembar_makna_diisi.tsv"), encoding="utf-8").read().splitlines()[1:] if l.strip()]
    harap = {"P": "Y", "K": "T", "K2": "T"}
    utuh = collections.defaultdict(lambda: collections.defaultdict(lambda: True))
    salah = collections.defaultdict(collections.Counter)
    for (m, kat, peran, s), v in zip(kunci["makna"], nm):
        ok = v == harap[peran]
        utuh[m][s] &= ok
        if not ok:
            salah[m][peran] += 1
    print("MAKNA (butir UTUH benar; gerbang ~85%) + HASIL saring:")
    for m in MODEL:
        semua, lolos, tolak = muat_makna(m)
        u = utuh[m]
        print("  %-12s utuh benar %d/%d (%.0f%%) | salah per peran %s | lolos saring %d/%d %s"
              % (m, sum(u.values()), len(u), 100.0 * sum(u.values()) / max(1, len(u)),
                 dict(salah[m]), len(lolos), semua, dict(tolak)))


if __name__ == "__main__":
    {"lembar": lembar, "hasil": hasil}[sys.argv[1]]()
