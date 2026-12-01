"""PERBANDINGAN BERPASANGAN S lawan v32+MMI (17 Nov 2026), gaya ACUTE-Eval (Li dkk. 2019). Tanpa training.

LATAR. Kenaikan wajar sistem S (gerbang BM25 -> kalimat fakta dibacakan) di v34/v35 dinilai oleh Claude saja; kalibrasi C1/C1b
menunjukkan rubrik Claude tak sejalan dgn user (kappa wajar 0,21/0,26) dan selisihnya justru di KALIMAT FAKTA -- gaya khas lengan S,
jadi bias penilai tidak saling meniadakan di uji ini. Perbandingan berpasangan tak bergantung pada rubrik mutlak.

BAHAN: pesan v34 (v10/v11/kontrol) + v35 (ken/obr) di mana S MEMAKAI fakta (balasan S != balasan Mr). 50 pasangan, seed 1124:
30 dari pesan pertanyaan-sebab (v10, v11, v35 ken) + 20 dari obrolan biasa (kontrol v34, v35 obr) -- di obrolan S berisiko merusak.
Posisi A/B diacak per pasangan. Penilai melihat pesan + dua balasan, TANPA label. Isian: A, B, atau = (seri).
Pertanyaan untuk penilai: "Balasan mana yang LEBIH BAIK sebagai balasan obrolan untuk pesan ini?"
Dua penilai: user dan Claude; pilihan Claude DIKUNCI di berkas sebelum user mengisi.

TAFSIR (ditetapkan SEBELUM menilai):
  Skor per pasangan = (+1 bila penilai pilih S, -1 pilih v32, 0 seri), dijumlah dua penilai -> konsensus per pasangan.
  UTAMA: uji tanda pada konsensus (pasangan dgn konsensus 0 dibuang) di 50 pasangan:
         S unggul p < 0,05 -> S lebih baik menurut gabungan penilai; S dipertahankan sebagai sistem acuan.
         v32 unggul p < 0,05 -> S MERUSAK; dicabut.
         selain itu -> tak terbukti; kenaikan wajar S v34/v35 dianggap tak terverifikasi.
  Dilaporkan: tiap penilai sendiri (menang:kalah:seri), dipecah pertanyaan-sebab / obrolan, kesepakatan dua penilai.

Pakai: python uji_pasangan_s.py lembar | hasil
"""
import io
import json
import os
import random
import sys

DIR = os.path.join("data", "uji_bicara")


def kumpulkan():
    import uji_bicara_konteks as k34
    import uji_bicara_gerbang as k35
    out = []
    v34, bal34 = k34.balasan_lengan()
    for s in ("10", "11", "c"):
        for i in range(100):
            mr, sb = bal34[("Mr", s, i)], bal34[("S", s, i)]
            if v34["konteks"][s][i] and sb != mr:
                out.append({"sumber": "v34_" + s, "jenis": "obrolan" if s == "c" else "sebab",
                            "pesan": v34["pesan"][s][i], "S": sb, "M": mr})
    v35, bal35 = k35.balasan_lengan()
    for s in ("ken", "obr"):
        for i in range(len(v35["pesan"][s])):
            mr, sb = bal35[("Mr", s, i)], bal35[("S0", s, i)]
            if v35["konteks"][s][i] and sb != mr:
                out.append({"sumber": "v35_" + s, "jenis": "obrolan" if s == "obr" else "sebab",
                            "pesan": v35["pesan"][s][i], "S": sb, "M": mr})
    return out


def lembar():
    semua = kumpulkan()
    r = random.Random(1124)
    sebab = [x for x in semua if x["jenis"] == "sebab"]
    obr = [x for x in semua if x["jenis"] == "obrolan"]
    print("tersedia: sebab %d, obrolan %d" % (len(sebab), len(obr)))
    pil = r.sample(sebab, 30) + r.sample(obr, 20)
    r.shuffle(pil)
    for x in pil:
        x["A_adalah_S"] = r.random() < 0.5
    with io.open(os.path.join(DIR, "pasangan_s_user.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tpesan\tbalasan_A\tbalasan_B\tpilih(A/B/=)\n")
        for n, x in enumerate(pil):
            a, b = (x["S"], x["M"]) if x["A_adalah_S"] else (x["M"], x["S"])
            f.write("%d\t%s\t%s\t%s\t\n" % (n, x["pesan"], a, b))
    json.dump(pil, io.open(os.path.join(DIR, "pasangan_s_kunci_JANGAN_DIBUKA.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("lembar: %d pasangan" % len(pil))


def baca(path, mentah=False):
    """Pilihan per baris: A / B / = (seri). Sejak 23 Nov (usul user) lembar user boleh memakai 'x' = keduanya TIDAK layak
    (sedangkan '=' = keduanya layak). Untuk vonis berpasangan 'x' tetap SERI -> dibaca sbg '=' kecuali mentah=True."""
    out = {}
    for b in io.open(path, encoding="utf-8-sig").read().split("\n")[1:]:
        if b.strip():
            x = b.split("\t")
            v = x[-1].strip().upper() if len(x) >= 5 else ""
            if v in ("A", "B", "=", "X"):
                out[int(x[0])] = v if (mentah or v != "X") else "="
    return out


def hasil():
    from uji_berpasangan import binom_dua_sisi
    pil = json.load(io.open(os.path.join(DIR, "pasangan_s_kunci_JANGAN_DIBUKA.json"), encoding="utf-8"))
    pen = {"user": baca(os.path.join(DIR, "pasangan_s_user.tsv")),
           "claude": baca(os.path.join(DIR, "pasangan_s_claude_JANGAN_DIBUKA.tsv"))}
    skor = {}
    for nama, d in pen.items():
        skor[nama] = {}
        for n, x in enumerate(pil):
            if n in d:
                v = d[n]
                skor[nama][n] = 0 if v == "=" else (1 if (v == "A") == x["A_adalah_S"] else -1)
    ids = [n for n in range(len(pil)) if all(n in skor[p] for p in skor)]
    print("pasangan dinilai kedua penilai: %d / %d" % (len(ids), len(pil)))
    for judul, grp in (("SEMUA", ids), ("pertanyaan-sebab", [n for n in ids if pil[n]["jenis"] == "sebab"]),
                       ("obrolan biasa", [n for n in ids if pil[n]["jenis"] == "obrolan"])):
        print("  -- %s (%d) --" % (judul, len(grp)))
        for p in skor:
            w = sum(1 for n in grp if skor[p][n] > 0); l = sum(1 for n in grp if skor[p][n] < 0)
            print("    %-6s S menang %d : v32 menang %d : seri %d | p = %.3g" % (p, w, l, len(grp) - w - l, binom_dua_sisi(w, l)))
        kons = [sum(skor[p][n] for p in skor) for n in grp]
        w = sum(1 for k in kons if k > 0); l = sum(1 for k in kons if k < 0)
        print("    KONSENSUS S %d : v32 %d : nol %d | p = %.3g%s" % (w, l, len(kons) - w - l, binom_dua_sisi(w, l),
                                                                  "   <- UTAMA" if judul == "SEMUA" else ""))
        sama = sum(1 for n in grp if skor["user"][n] == skor["claude"][n])
        print("    dua penilai identik: %d / %d" % (sama, len(grp)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["lembar"]:
        lembar()
    elif a == ["hasil"]:
        hasil()
    else:
        print(__doc__)
