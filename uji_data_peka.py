"""UJI BICARA v41 -- DATA k5 lawan k4 DENGAN ALAT UKUR PEKA (20 Nov 2026). Tanpa training.

LATAR. UKUR JENUH DATA (20 Nov): di set bersih, sft_k5_d464 -0,039 nats/token lawan sft_k4_d464 (KI tanpa 0) -> data masih
tuas di LOSS. v38 (60 pesan) seri. Pertanyaan: apakah keuntungan loss itu menjelma balasan yang lebih baik bila diukur
dengan pesan jauh lebih banyak?

DITETAPKAN SEBELUM MELIHAT HASIL (juga di HASIL_EKSPERIMEN.md "UJI BICARA v41")
--------------------------------
PESAN: 300 pembuka (giliran pertama) percakapan lengan KONTROL pilot ragam (generator & resep k5, dibuat 19 Nov, TAK PERNAH
  dilihat model mana pun), hanya topik tahap 4 (dilihat k4 DAN k5 -> bukan efek topik). Syarat: 4-30 kata; tidak persis
  sama (huruf kecil, spasi dirapikan) dgn baris mana pun di korpus pretraining k4/k5 atau pesan sft_k4/sft_k5; satu per
  percakapan; diundi seed 1170. Claude tidak menulis pesan maupun balasan -> panel sah.
LENGAN (resep v25/v38 identik):
  k4 = sft_k4_d464, 0,6/0,8   |   k5 = sft_k5_d464, 0,5/0,9   |   kolam 8 calon (seed 8000+8i+j), M = MMI baku (pilih_mmi)
UTAMA: PANEL JURI v2 berpasangan M k5 lawan M k4 (sisi acak seed 1171, identik = seri). Data TERBUKTI sebagai tuas bicara
  bila k5 menang lebih banyak DAN p < 0,05 (uji tanda dua sisi). Seri -> keuntungan loss -0,039 TIDAK menjelma balasan
  lebih baik pada ukuran ini (hambatan = penerjemahan loss -> bicara, bukan jumlah data).
CEK USER: 10 pasangan acak (seed 1172); >= 3 berlawanan arah dgn panel -> panel dicurigai, vonis ditunda.

Pakai: python uji_data_peka.py pesan | siapkan | lembar | hasil
"""
import io
import json
import os
import random
import re
import subprocess
import sys

import uji_bicara_konteks as k

DIR = k.DIR
PESAN = os.path.join(DIR, "pesan_v41.tsv")
CK = {"k4": ("checkpoints/sft_k4_d464.bin", 0.6, 0.8), "k5": ("checkpoints/sft_k5_d464.bin", 0.5, 0.9)}
CALON = os.path.join(DIR, "calon_v41.json")
N_PESAN = 300


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def buat_pesan():
    T4 = {l.strip().lower() for l in io.open("data/topik_tahap4.txt", encoding="utf-8") if l.strip()}
    kand = []
    for ci, l in enumerate(io.open("data/colab_ragam/ragam_kontrol_dialog.jsonl", encoding="utf-8")):
        if not l.strip():
            continue
        c = json.loads(l)
        if c["topik"].strip().lower() not in T4 or not c["giliran"]:
            continue
        m = c["giliran"][0].replace("\t", " ").replace("\n", " ").strip()
        if 4 <= len(m.split()) <= 30:
            kand.append((ci, m))
    target = {_norm(m) for _, m in kand}
    seen = set()
    for p in ("data/pretrain_dialog_colab4.txt", "data/pretrain_dialog_colab5.txt"):
        with io.open(p, encoding="utf-8") as f:
            for b in f:
                n = _norm(b)
                if n in target:
                    seen.add(n)
    for p in ("data/sft_k4_train.tsv", "data/sft_k5_train.tsv", "data/sft_k5_val.tsv"):
        with io.open(p, encoding="utf-8") as f:
            for b in f:
                n = _norm(b.split("\t")[0])
                if n in target:
                    seen.add(n)
    bersih, dup = [], set()
    for ci, m in kand:
        n = _norm(m)
        if n in seen or n in dup:
            continue
        dup.add(n)
        bersih.append((ci, m))
    pil = sorted(random.Random(1170).sample(bersih, N_PESAN))
    with io.open(PESAN, "w", encoding="utf-8", newline="\n") as f:
        for ci, m in pil:
            f.write("%d\t%s\n" % (ci, m))
    print("kandidat t4 %d, tersingkir (ada di korpus/SFT) %d, ganda %d, bersih %d -> %d pesan di %s" % (
        len(kand), sum(1 for _, m in kand if _norm(m) in seen), len(kand) - len(bersih) -
        sum(1 for _, m in kand if _norm(m) in seen), len(bersih), len(pil), PESAN))


def pesan():
    return [l.rstrip("\n").split("\t")[1] for l in io.open(PESAN, encoding="utf-8") if l.strip()]


def siapkan():
    ps = pesan()
    n = len(ps)
    out = {"pesan": ps, "calon": {}}
    for l, (ck, suhu, top_p) in CK.items():
        k.SUHU, k.TOP_P = suhu, top_p
        h = k.banyak([(ck, ps[i], "", 8000 + k.N_CALON * i + j) for i in range(n) for j in range(k.N_CALON)])
        out["calon"][l] = [h[i * k.N_CALON:(i + 1) * k.N_CALON] for i in range(n)]
        print("  %s (%.1f/%.1f): calon kosong %d" % (l, suhu, top_p, sum(1 for cs in out["calon"][l] for c in cs if not c)),
              flush=True)
    json.dump(out, io.open(CALON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for l, (ck, _, _) in CK.items():
        subprocess.run([sys.executable, "pilih_mmi.py", "siapkan", "v41" + l, CALON, l, "x", ck], check=True)


def balasan():
    v = json.load(io.open(CALON, encoding="utf-8"))
    n = len(v["pesan"])
    b = {}
    for l in CK:
        pil = [int(x) for x in io.open(os.path.join(DIR, "mmi_v41%s_pilih.txt" % l)).read().split()]
        b[l] = [v["calon"][l][i][pil[i]] for i in range(n)]
    return v["pesan"], b


def lembar():
    ps, b = balasan()
    r = random.Random(1171)
    urut = list(range(len(ps)))
    r.shuffle(urut)
    kunci, n = [], 0
    with io.open(os.path.join(DIR, "pasangan_v41.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tpesan\tbalasan_A\tbalasan_B\tpilih(A/B/=)\n")
        for i in urut:
            if b["k5"][i] == b["k4"][i]:
                kunci.append({"no": None, "i": i})
                continue
            a_k5 = r.random() < 0.5
            x, y = (b["k5"][i], b["k4"][i]) if a_k5 else (b["k4"][i], b["k5"][i])
            f.write("%d\t%s\t%s\t%s\t\n" % (n, ps[i], x or "(kosong)", y or "(kosong)"))
            kunci.append({"no": n, "i": i, "A_adalah_k5": a_k5})
            n += 1
    json.dump(kunci, io.open(os.path.join(DIR, "pasangan_v41_kunci_JANGAN_DIBUKA.json"), "w"))
    cek = sorted(random.Random(1172).sample(range(n), 10))
    L = io.open(os.path.join(DIR, "pasangan_v41.tsv"), encoding="utf-8").read().split("\n")
    with io.open(os.path.join(DIR, "cek_v41_user.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write(L[0] + "\n")
        f.writelines(L[1 + c] + "\n" for c in cek)
    print("pasangan %d (identik %d); cek user 10 baris: %s" % (n, len(kunci) - n, cek))


def hasil():
    from uji_berpasangan import binom_dua_sisi
    from uji_pasangan_s import baca
    semua = json.load(io.open(os.path.join(DIR, "pasangan_v41_kunci_JANGAN_DIBUKA.json")))
    kunci = [c for c in semua if c["no"] is not None]
    iden = len(semua) - len(kunci)
    panel = baca(os.path.join(DIR, "panel_v41.tsv"))
    w = sum(1 for c in kunci if panel[c["no"]] != "=" and (panel[c["no"]] == "A") == c["A_adalah_k5"])
    l = sum(1 for c in kunci if panel[c["no"]] != "=" and (panel[c["no"]] == "A") != c["A_adalah_k5"])
    print("  PANEL (UTAMA) k5 %d : k4 %d : seri %d (identik %d) | p = %.3g" % (w, l, len(kunci) - w - l + iden, iden,
                                                                           binom_dua_sisi(w, l)))
    p = os.path.join(DIR, "cek_v41_user.tsv")
    u = baca(p) if os.path.exists(p) else {}
    if u:
        lawan = sum(1 for n in u if u[n] in "AB" and panel[n] in "AB" and u[n] != panel[n])
        sama = sum(1 for n in u if u[n] == panel[n])
        print("  CEK USER: %d baris, identik %d, berlawanan arah %d -> %s" % (
            len(u), sama, lawan, "PANEL DICURIGAI" if lawan >= 3 else "panel dipercaya"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"pesan": buat_pesan, "siapkan": siapkan, "lembar": lembar, "hasil": hasil}.get(
        a[0] if a else "", lambda: print(__doc__))()
