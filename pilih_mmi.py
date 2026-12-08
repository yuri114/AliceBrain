"""Pemilihan balasan MMI dari kolam 8 calon (13 Okt 2026) -- tanpa training, tanpa data baru.

KENAPA ADA
----------
Uji bicara v17: kolam calon model 8 epoch lebih baik daripada calon pertamanya (encoder memilih nyambung 40% lawan 30%).
Calon pertama (sampling) sering balasan GENERIK yang cocok untuk pesan apa pun ("Wah, keren banget!"). MMI-antiLM
(Li dkk. 2016): skor(r) = log P(r|m) - LAMBDA * log P(r) -- hadiahi balasan yang KHUSUS untuk pesan ini.

P(r) DIPERKIRAKAN sebagai rata-rata P(r|m') atas K pesan LAIN acak dari set uji yang sama (marginal atas pesan), dengan
model SFT yang sama -- tak perlu model bahasa terpisah, dan bentuk masukannya tetap bentuk yang dilatih SFT.
log P dihitung skor_sft_gpu.exe (diverifikasi: rata nll val k3 = 2,1340, sama persis dengan log latih_sft_gpu).

DITETAPKAN SEBELUM MELIHAT HASIL: LAMBDA = 0,5 (nilai baku literatur), K = 8, seed 1310. Tanpa penyetelan.

Pakai: python pilih_mmi.py siapkan <kode> <calon.json> <kunci_calon> <kunci_pesan> <ckpt>
       -> menulis data/uji_bicara/mmi_<kode>.tsv/.bin, menjalankan skor_sft_gpu, menulis mmi_<kode>_pilih.txt
"""
import io
import json
import math
import os
import random
import subprocess
import sys

DIR = os.path.join("data", "uji_bicara")
LAMBDA = 0.5
K = 8
SEED = 1310
N_CALON = 8


def _jalankan(cmd, keluaran):
    """Audit 8 Des: hapus keluaran LAMA dulu, lalu cek kode keluar. Dulu kegagalan buat_sft/skor_sft_gpu tak dicek,
    sehingga berkas .bin/_skor.txt sisa run sebelumnya (kode sama) bisa terbaca diam-diam."""
    for k in keluaran:
        if os.path.exists(k):
            os.remove(k)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not all(os.path.exists(k) for k in keluaran):
        sys.exit("GAGAL (kode %d): %s\n%s%s" % (r.returncode, " ".join(cmd), r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout


def siapkan(kode, path_calon, kunci_calon, kunci_pesan, ckpt):
    v = json.load(io.open(path_calon, encoding="utf-8"))
    pesan = v["pesan"][kunci_pesan] if isinstance(v["pesan"], dict) else v["pesan"]
    calon = v["calon"][kunci_calon]
    # Ukuran kolam dari datanya sendiri (v22 13 Okt: kolam 32). Untuk kolam 8 urutan RNG identik dengan sebelumnya.
    n_calon = len(calon[0])
    assert len(pesan) == len(calon) and all(len(c) == n_calon for c in calon)
    rnd = random.Random(SEED)
    baris, peta = [], []          # peta[i] = (pesan_idx, calon_idx, jenis: 0 = pesan sendiri, 1 = pesan lain)
    for i, cs in enumerate(calon):
        lain = [rnd.sample([x for x in range(len(pesan)) if x != i], K) for _ in range(n_calon)]
        for j, r in enumerate(cs):
            assert r and "\t" not in r and "\n" not in r, (i, j, r)
            baris.append("%s\t%s" % (pesan[i], r)); peta.append((i, j, 0))
            for x in lain[j]:
                baris.append("%s\t%s" % (pesan[x], r)); peta.append((i, j, 1))
    tsv = os.path.join(DIR, "mmi_%s.tsv" % kode)
    io.open(tsv, "w", encoding="utf-8", newline="\n").write("\n".join(baris) + "\n")
    binf = tsv[:-4] + ".bin"
    daftar = tsv[:-4] + "_dilewati.txt"
    keluar = _jalankan(["./buat_sft.exe", tsv, "data/vocab_cerita.bpe", binf, daftar], [binf, daftar])
    print(keluar.strip().splitlines()[-3:] if keluar.strip() else "(buat_sft tanpa keluaran)")
    # Pasangan >65 token DILEWATI buat_sft (tak muat jendela). Dulu = assert gagal (urutan skor akan bergeser);
    # sejak 13 Okt buat_sft menulis nomor barisnya, jadi pasangan itu dibuang dari `peta` dan urutan tetap selaras:
    # pesan-lain yang terlewat -> P(r) dari pesan lain yang tersisa; pasangan pesan-SENDIRI terlewat -> calon tak dinilai.
    lewat = {int(x) for x in io.open(daftar).read().split()}
    if lewat:
        print("  dilewati (>65 token): %d pasangan -> dibuang dari perhitungan" % len(lewat))
    peta = [x for n, x in enumerate(peta) if n not in lewat]
    skor_path = tsv[:-4] + "_skor.txt"
    print(_jalankan(["./skor_sft_gpu.exe", ckpt, binf, skor_path], [skor_path]).strip())
    nll = [float(l.split()[0]) for l in io.open(skor_path) if l.strip()]
    assert len(nll) == len(peta), (len(nll), len(peta))
    sendiri, lain = {}, {}
    for (i, j, jenis), x in zip(peta, nll):
        lp = -x
        if jenis == 0:
            sendiri[(i, j)] = lp
        else:
            lain.setdefault((i, j), []).append(lp)
    pilih, ganti = [], 0
    for i in range(len(pesan)):
        skor = []
        for j in range(n_calon):
            if (i, j) not in sendiri or not lain.get((i, j)):
                skor.append(float("-inf"))      # tak bisa dinilai (pasangannya terlewat) -> tak ikut dipilih
                continue
            ls = lain[(i, j)]
            mx = max(ls)
            log_marg = mx + math.log(sum(math.exp(a - mx) for a in ls) / len(ls))
            skor.append(sendiri[(i, j)] - LAMBDA * log_marg)
        p = max(range(n_calon), key=lambda j: skor[j])
        pilih.append(p); ganti += (p != 0)
    io.open(os.path.join(DIR, "mmi_%s_pilih.txt" % kode), "w").write("\n".join(map(str, pilih)) + "\n")
    print("%s: %d pesan, MMI memilih calon selain yang pertama di %d pesan" % (kode, len(pesan), ganti))


# MMI-BIDI (13 Okt 2026, opsi 1 pilihan user): skor(r) = log P(r|m) + LAMBDA_BIDI * log P(m|r), P(m|r) dari MODEL TERBALIK
# (sft_balik_k3_d232: SFT pada pasangan SFT k3 yang ditukar). log P(m|r) menghadiahi balasan yang "menunjuk balik" ke isi
# pesan. LAMBDA_BIDI 0,5 DITETAPKAN SEBELUM hasil, tanpa penyetelan (Li dkk. 2016 memakai bobot sejenis).
LAMBDA_BIDI = 0.5


def _skor_pasangan(nama, baris, ckpt):
    """baris = daftar 'kiri<TAB>kanan' -> daftar -log P(kanan|kiri) (None bila pasangan terlewat >65 token)."""
    tsv = os.path.join(DIR, nama + ".tsv")
    io.open(tsv, "w", encoding="utf-8", newline="\n").write("\n".join(baris) + "\n")
    binf, daftar, skor_path = tsv[:-4] + ".bin", tsv[:-4] + "_dilewati.txt", tsv[:-4] + "_skor.txt"
    _jalankan(["./buat_sft.exe", tsv, "data/vocab_cerita.bpe", binf, daftar], [binf, daftar])
    lewat = {int(x) for x in io.open(daftar).read().split()}
    print(_jalankan(["./skor_sft_gpu.exe", ckpt, binf, skor_path], [skor_path]).strip())
    nll = iter(float(l.split()[0]) for l in io.open(skor_path) if l.strip())
    out = [None if n in lewat else next(nll) for n in range(len(baris))]
    assert next(nll, None) is None
    if lewat:
        print("  %s: %d pasangan terlewat (>65 token)" % (nama, len(lewat)))
    return out


def siapkan_bidi(kode, path_calon, kunci_calon, kunci_pesan, ckpt_maju, ckpt_balik):
    v = json.load(io.open(path_calon, encoding="utf-8"))
    pesan = v["pesan"][kunci_pesan] if isinstance(v["pesan"], dict) else v["pesan"]
    calon = v["calon"][kunci_calon]
    pasangan = [(i, j) for i in range(len(calon)) for j in range(N_CALON)]
    for i, j in pasangan:
        assert calon[i][j] and "\t" not in calon[i][j], (i, j)
    maju = _skor_pasangan("bidi_%s_maju" % kode, ["%s\t%s" % (pesan[i], calon[i][j]) for i, j in pasangan], ckpt_maju)
    balik = _skor_pasangan("bidi_%s_balik" % kode, ["%s\t%s" % (calon[i][j], pesan[i]) for i, j in pasangan], ckpt_balik)
    skor = {}
    for (i, j), f, b in zip(pasangan, maju, balik):
        skor[(i, j)] = float("-inf") if f is None or b is None else -f + LAMBDA_BIDI * -b
    pilih = [max(range(N_CALON), key=lambda j: skor[(i, j)]) for i in range(len(calon))]
    io.open(os.path.join(DIR, "bidi_%s_pilih.txt" % kode), "w").write("\n".join(map(str, pilih)) + "\n")
    print("%s: %d pesan, MMI-bidi memilih calon selain yang pertama di %d pesan" % (kode, len(pilih), sum(p != 0 for p in pilih)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["siapkan"] and len(a) == 6:
        siapkan(*a[1:])
    elif a[:1] == ["siapkan_bidi"] and len(a) == 7:
        siapkan_bidi(*a[1:])
    else:
        print(__doc__)
