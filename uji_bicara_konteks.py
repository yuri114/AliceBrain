"""UJI BICARA v34 (17 Nov 2026) -- PILOT C, FAKTA DI KONTEKS, BALASAN BEBAS. Tanpa training.

LATAR. Pilot C (jalankan_konteks_pilot.ps1, uji_konteks.py): di penggaris PEMILIHAN, pilot 56,4 lawan v32 MMI 41,0, tapi
pilot ~ "BM25 lolos gerbang, kalimat fakta disalin" 55,0 -> penggaris pemilihan jenuh. Yang belum diukur: balasan yang
DIBANGKITKAN bebas dgn fakta di konteks. Uji asap: model membacakan fakta konteks kata demi kata, juga fakta yang salah.

LENGAN (pesan & seed calon SAMA dgn v31/v32, dekode SAMA 0,6/0,8, kolam 8, MMI lambda 0,5 K 8 seed 1310 = pilih_mmi):
  Mr = v32 (sft_rehearsal_pt_d464), MMI, tanpa konteks -- calon & pilihan DIPAKAI ULANG dari calon_v32.json / mmi_r*_32
       (cek determinisme), tapi DINILAI ULANG buta di lembar ini.
  Mk = pilot (konteks_pilot_d464_ep2), konteks = gerbang BM25 (data_prep/bm25_fakta.py), MMI dgn konteks: log P(r|K_i,m_i)
       - 0,5 log rata P(r|K_x,m_x) atas 8 pesan lain (K_x = konteks gerbang pesan x).
  S  = SISTEM TANPA MODEL BARU: gerbang lolos -> kalimat fakta BM25 apa adanya; tidak lolos -> balasan Mr. (Patokan non-model:
       apakah pilot menyumbang apa pun di atas pencarian + v32?)
SET: v10 (100: 50 tercakup / 50 tak tercakup, pesan_v10_belah.json), v11 "kenapa" alami (100), kontrol bukan kenapa (100).
Lembar buta: pesan + balasan saja (tanpa konteks, tanpa lengan), butir identik digabung, diacak SEED + 34.
Konvensi nilai v29-v33: "nggak tahu" polos = nyambung; tautologi = nyambung tak wajar; jelaskan salah tapi topik kena = 1/0;
fakta topik lain = 0/0.

TAFSIR (ditetapkan SEBELUM membangkitkan):
  UTAMA     : WAJAR Mk lawan Mr di 50 v10 TERCAKUP, binomial berpasangan p < 0,05 -> generasi dgn konteks MENJAWAB benar.
  KEPUTUSAN : Mk lawan S di SEMUA 300 pesan, nyambung DAN wajar:
              Mk > S (p < 0,05) di salah satu tanpa kalah (p < 0,05) di yang lain -> model menyumbang di atas pencarian; jalan
                                penuh (pretraining T 128 + SFT ~31 jam) LAYAK dibicarakan -- butuh aba-aba.
              selain itu        -> SFT konteks TIDAK menambah apa pun di atas BM25 + gerbang + v32; jalur SFT-konteks berhenti,
                                jalan penuh TIDAK dijalankan.
  PENJAGA   : NYAMBUNG Mk lawan Mr di kontrol (100) tak boleh turun dgn p < 0,05 (held-out: abaikan GAGAL +0,225).
  Dilaporkan: v10 tak tercakup, v11, wajar kontrol; S lawan Mr (nilai sistem tanpa training).
BATAS: v10 ramah-leksikal (gerbang dikalibrasi di DEV, tak disetel di v10); penilai Claude = pembuat; kalimat fakta dibacakan
mudah dikenali (lengan tak benar-benar buta untuk gaya itu, sama seperti v32).

Pakai: python uji_bicara_konteks.py siapkan | lembar | hasil <nilai.tsv>
"""
import io
import json
import math
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "data_prep")
from bm25_fakta import Bm25Fakta

DIR = os.path.join("data", "uji_bicara")
VOCAB = os.path.join("data", "vocab_cerita.bpe")
CK_K = "checkpoints/konteks_pilot_d464_ep2.bin"
SUHU, TOP_P, PANJANG, N_CALON = 0.6, 0.8, 40, 8
LAMBDA, K, SEED_MMI = 0.5, 8, 1310
SEED = 20260925
SET = ("10", "11", "c")
LENGAN = ("Mr", "Mk", "S")
PEKERJA, THREAD = 4, "5"


def bangkitkan(ck, pesan, konteks, seed):
    arg = ["./generate_konteks.exe", pesan + "\r\n", str(PANJANG), ck, VOCAB, str(SUHU), str(TOP_P), str(seed), "f32",
           konteks]
    out = subprocess.run(arg, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    penanda = "(%d token)\n\n" % PANJANG
    if penanda not in out:
        return ""
    t = out.split(penanda, 1)[1]
    if konteks:
        assert t.startswith(konteks), (konteks, t[:80])
        t = t[len(konteks):].lstrip("\r\n")
    if t.startswith(pesan):
        t = t[len(pesan):]
    t = t.lstrip("\r\n")
    return re.split(r"[\r\n]", t, maxsplit=1)[0].strip()


def banyak(tugas):
    os.environ["OMP_NUM_THREADS"] = THREAD
    with ThreadPoolExecutor(PEKERJA) as ex:
        return list(ex.map(lambda t: bangkitkan(*t), tugas))


def skor_pasangan(nama, baris, ck):
    """baris = (konteks, pesan, balasan) -> -log P(balasan | konteks, pesan) atau None bila terlewat."""
    tsv = os.path.join(DIR, nama + ".tsv")
    io.open(tsv, "w", encoding="utf-8", newline="\n").write("".join("%s\t%s\t%s\n" % b for b in baris))
    binf, lw, sk = tsv[:-4] + ".bin", tsv[:-4] + "_lewat.txt", tsv[:-4] + "_skor.txt"
    subprocess.run(["./buat_sft_konteks.exe", tsv, VOCAB, binf, lw, "128", "konteks"], capture_output=True, check=True)
    r = subprocess.run(["./skor_sft_gpu_batch.exe", ck, binf, sk, "64"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lewat = {int(x) for x in io.open(lw).read().split()}
    it = iter(float(l.split()[0]) for l in io.open(sk) if l.strip())
    out = [None if n in lewat else next(it) for n in range(len(baris))]
    assert next(it, None) is None
    return out


def mmi(nama, pesan, ctx, calon, ck):
    """Sama dgn pilih_mmi.siapkan (urutan RNG identik), tapi tiap pasangan membawa konteks gerbang pesannya."""
    rnd = random.Random(SEED_MMI)
    baris, peta = [], []
    for i, cs in enumerate(calon):
        lain = [rnd.sample([x for x in range(len(pesan)) if x != i], K) for _ in range(len(cs))]
        for j, r in enumerate(cs):
            if not r:
                continue
            baris.append((ctx[i], pesan[i], r)); peta.append((i, j, 0))
            for x in lain[j]:
                baris.append((ctx[x], pesan[x], r)); peta.append((i, j, 1))
    nll = skor_pasangan("mmi_k%s_34" % nama, baris, ck)
    sendiri, lainx = {}, {}
    for (i, j, jenis), x in zip(peta, nll):
        if x is None:
            continue
        (sendiri.__setitem__((i, j), -x) if jenis == 0 else lainx.setdefault((i, j), []).append(-x))
    pilih = []
    for i in range(len(pesan)):
        s = []
        for j in range(N_CALON):
            if (i, j) not in sendiri or not lainx.get((i, j)):
                s.append(float("-inf")); continue
            ls = lainx[(i, j)]; mx = max(ls)
            s.append(sendiri[(i, j)] - LAMBDA * (mx + math.log(sum(math.exp(a - mx) for a in ls) / len(ls))))
        pilih.append(max(range(N_CALON), key=lambda j: s[j]))
    return pilih


def siapkan():
    v32 = json.load(io.open(os.path.join(DIR, "calon_v32.json"), encoding="utf-8"))
    assert v32["pengaturan"]["r"] == ["checkpoints/sft_rehearsal_pt_d464.bin", SUHU, TOP_P]
    pesan = v32["pesan"]
    # cek determinisme calon r (generate_konteks tanpa konteks == generate_ringan, terverifikasi 12/12)
    ulang = banyak([("checkpoints/sft_rehearsal_pt_d464.bin", pesan["10"][0], "", 8000 + j) for j in range(5)])
    assert ulang == v32["calon"]["r10"][0][:5], "calon r tak terulang -- jangan pakai ulang"
    print("  cek determinisme r: 5/5 identik dgn calon_v32", flush=True)
    m = Bm25Fakta()
    out = {"pesan": pesan, "konteks": {}, "indeks_fakta": {}, "calon": {}, "pilih": {}}
    for s in SET:
        kk = [m.konteks(p) for p in pesan[s]]
        ctx = [k for k, _ in kk]
        out["konteks"][s], out["indeks_fakta"][s] = ctx, [j for _, j in kk]
        hasil = banyak([(CK_K, pesan[s][i], ctx[i], 8000 + N_CALON * i + j) for i in range(100) for j in range(N_CALON)])
        cal = [hasil[i * N_CALON:(i + 1) * N_CALON] for i in range(100)]
        out["calon"]["k" + s] = cal
        out["pilih"]["k" + s] = mmi(s, pesan[s], ctx, cal, CK_K)
        print("  k%s: berkonteks %d/100, calon kosong %d, MMI ganti %d" % (
            s, sum(1 for c in ctx if c), sum(1 for cs in cal for c in cs if not c),
            sum(1 for p in out["pilih"]["k" + s] if p)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v34.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def balasan_lengan():
    v = json.load(io.open(os.path.join(DIR, "calon_v34.json"), encoding="utf-8"))
    v32 = json.load(io.open(os.path.join(DIR, "calon_v32.json"), encoding="utf-8"))
    baca = lambda n: [int(x) for x in io.open(os.path.join(DIR, n)).read().split()]
    bal = {}
    for s in SET:
        pr = baca("mmi_r%s_32_pilih.txt" % s)
        for i in range(100):
            mr = v32["calon"]["r" + s][i][pr[i]]
            bal[("Mr", s, i)] = mr
            bal[("Mk", s, i)] = v["calon"]["k" + s][i][v["pilih"]["k" + s][i]]
            bal[("S", s, i)] = v["konteks"][s][i] or mr
    return v, bal


def lembar():
    v, bal = balasan_lengan()
    unik, kunci = {}, {}
    for (l, s, i), b in bal.items():
        k = (s, i, b)
        if k not in unik:
            unik[k] = len(unik)
        kunci.setdefault(unik[k], []).append([l, s, i])
    urut = list(unik.items())
    random.Random(SEED + 34).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v34.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((s, i, b), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][s][i], b if b else "(kosong)"))
    json.dump({str(id_baru[k]): x for k, x in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v34_JANGAN_DIBUKA.json"), "w"))
    print("lembar v34: %d butir unik (dari %d balasan)" % (len(urut), len(bal)))


def hasil(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v34_JANGAN_DIBUKA.json")))
    belah = json.load(io.open(os.path.join(DIR, "pesan_v10_belah.json"), encoding="utf-8"))
    v = json.load(io.open(os.path.join(DIR, "calon_v34.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {}
    for idb, pasang in kunci.items():
        for l, s, i in pasang:
            per[(l, s, i)] = nilai[idb]
    kel = [("v10 TERCAKUP (50) -- UTAMA wajar", [("10", i) for i in sorted(belah["tercakup"])]),
           ("v10 TAK TERCAKUP (50)", [("10", i) for i in sorted(belah["tak_tercakup"])]),
           ("v11 kenapa ALAMI (100)", [("11", i) for i in range(100)]),
           ("kontrol bukan kenapa (100) -- PENJAGA nyambung Mk lawan Mr", [("c", i) for i in range(100)]),
           ("SEMUA 300 -- KEPUTUSAN Mk lawan S", [(s, i) for s in SET for i in range(100)])]
    for judul, ii in kel:
        nk = sum(1 for s, i in ii if v["konteks"][s][i])
        print("  -- %s | berkonteks %d/%d --" % (judul, nk, len(ii)))
        for l in LENGAN:
            xs = [per[(l, s, i)] for s, i in ii]
            print("    %-3s nyambung %5.1f%%  wajar %5.1f%%" % (
                l, 100.0 * sum(a for a, _ in xs) / len(xs), 100.0 * sum(b for _, b in xs) / len(xs)))
        for x, y in (("Mk", "Mr"), ("Mk", "S"), ("S", "Mr")):
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for s, i in ii if per[(x, s, i)][j] and not per[(y, s, i)][j])
                b = sum(1 for s, i in ii if per[(y, s, i)][j] and not per[(x, s, i)][j])
                print("    %-8s %-2s lawan %-2s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["siapkan"]:
        siapkan()
    elif a == ["lembar"]:
        lembar()
    elif a[:1] == ["hasil"] and len(a) == 2:
        hasil(a[1])
    else:
        print(__doc__)
