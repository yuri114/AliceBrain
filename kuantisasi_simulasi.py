"""Q1 KUANTISASI SIMULASI (24 Des 2026; pra-registrasi HASIL_EKSPERIMEN.md "PRA-REGISTRASI Q1 KUANTISASI SIMULASI").

Tanpa training. Tiap matriks checkpoint dikuantisasi lalu dikembalikan ke double ("kuantisasi simulasi"), ditulis sebagai
checkpoint sementara, lalu diskor dgn skor_sft_gpu_batch.exe. Byte/param dihitung seolah format itu benar-benar disimpan
(bobot k-bit + skala fp16 per kelompok). Engine inferensi berformat rendah BELUM ada -- ini studi "berapa rendah aman".

Model: juara dpo3_k5_L4d356 (bisa diganti --ckpt).
Alur (dev -> pilih -> ujian sekali):
  python kuantisasi_simulasi.py dev       # DEV = data/sft_k5_val.bin: seragam + sensitivitas per kelompok + embedding per frekuensi
                                          #  + campuran (aturan otomatis di bawah). Boleh dijalankan ulang (hasil disimpan).
  python kuantisasi_simulasi.py ujian     # UJIAN = set kontrol bersih, SEKALI, hanya konfigurasi terpilih (menolak jalan dua kali)
  python kuantisasi_simulasi.py laporan   # cetak ulang tabel
  python kuantisasi_simulasi.py cek       # uji CPU saja (tanpa GPU): bolak-balik f64 identik bit, galat & byte tiap skema

Skema (per matriks; vektor -- LayerNorm & bias, 21,5 rb param -- SELALU fp16):
  f64 f32 f16 bf16 | i<k><s|a><g>: k bit, s = simetris absmax (skala fp16), a = asimetris min/max (skala + min fp16),
  kelompok g elemen di sepanjang sumbu MASUKAN tiap kanal keluaran (g = c: satu kelompok per kanal). d_model 356 = 4 x 89 tak
  habis dibagi 32/64 -> kelompok terakhir lebih pendek (ditandai NaN, tak ikut min/max). Sumbu masukan: W_* (masuk x keluar) =
  sumbu 0; emb_karakter & emb_posisi (baris = token/posisi) = sumbu 1 (emb merangkap kepala keluaran: logit = h . emb^T).
"""
import argparse
import itertools
import json
import os
import re
import subprocess
import sys

import numpy as np

KAP_DEV = "data/sft_k5_val.bin"
KONTROL = "data/colab_ragam/_pasangan_kontrol.bin"
SKOR = "./skor_sft_gpu_batch.exe"
TOK = "data/pretrain_dialog_colab5.txt.tok"
OUT = "data/kuant"
S4 = "i4a64"            # skema 4-bit tetap utk sensitivitas & campuran (dipra-registrasi, bukan dipilih sesudah hasil)
S8 = "i8sc"             # int8 simetris per kanal
ANGGARAN = (0.008, 0.006, 0.004)   # aturan campuran: jumlah perkiraan delta dev <= anggaran; ukur; bila dev > 0,010 coba berikutnya
BATAS = 0.010


# ---------------------------------------------------------------- checkpoint
def tata_letak(cfg):
    V, L, D, H, F, T = cfg
    t = [("emb", "emb_karakter", (V, D), 1), ("pos", "emb_posisi", (T, D), 1),
         ("vektor", "ln_akhir_g", (1, D), None), ("vektor", "ln_akhir_b", (1, D), None), ("vektor", "b_out", (1, V), None)]
    for l in range(L):
        p = "L%d." % l
        t += [(p + "wo", p + "W_o", (D, D), 0)]
        t += [("vektor", p + n, (1, D), None) for n in ("ln1_g", "ln1_b", "ln2_g", "ln2_b")]
        t += [(p + "ff1", p + "W_ff1", (D, F), 0), ("vektor", p + "b_ff1", (1, F), None),
              (p + "ff2", p + "W_ff2", (F, D), 0), ("vektor", p + "b_ff2", (1, D), None)]
        for x in "qkv":
            t += [(p + "qkv", p + "W_%s%d" % (x, h), (D, D // H), 0) for h in range(H)]
    return t


def baca_ckpt(p):
    b = open(p, "rb").read()
    cfg = tuple(int(x) for x in np.frombuffer(b[:24], "<i4"))
    if cfg[3] < 0:   # A2 (27 Des 2026): bit tanda n_head = penanda RMSNorm (engine/model.hpp PENANDA_RMS)
        raise SystemExit("checkpoint RMSNorm (A2) belum didukung kuantisasi -- dukungan ditambahkan bila A2 diadopsi")
    if cfg[4] < 0:   # A3 (30 Des 2026): bit tanda d_ff = penanda FFN SwiGLU (engine/model.hpp PENANDA_SWIGLU)
        raise SystemExit("checkpoint FFN SwiGLU (A3) belum didukung kuantisasi -- dukungan ditambahkan bila A3 diadopsi")
    if cfg[5] < 0:   # A4 (30 Des 2026): bit tanda seq_len = penanda RoPE (engine/model.hpp PENANDA_ROPE)
        raise SystemExit("checkpoint RoPE (A4) belum didukung kuantisasi -- dukungan ditambahkan bila A4 diadopsi")
    w = np.frombuffer(b[24:], "<f8")
    lay, out, i = tata_letak(cfg), [], 0
    for kel, nama, sh, ax in lay:
        n = sh[0] * sh[1]
        out.append((kel, nama, w[i:i + n].reshape(sh), ax)); i += n
    assert i == w.size, "ukuran checkpoint tak cocok dgn tata letak (%d vs %d)" % (i, w.size)
    return b[:24], out


def tulis_ckpt(p, kepala, tensor):
    with open(p + ".tmp", "wb") as f:
        f.write(kepala)
        for t in tensor:
            f.write(np.ascontiguousarray(t, dtype="<f8").tobytes())
    os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- skema
def f16(x):
    return x.astype(np.float16).astype(np.float64)


def bf16(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32).astype(np.float64)


def kuant_kelompok(X, k, asim, g):
    """X (n_keluar, n_masuk). Kembalikan (X hasil bolak-balik, byte)."""
    n_out, n_in = X.shape
    g = n_in if g == 0 else g
    ng = -(-n_in // g)
    G = np.pad(X, ((0, 0), (0, ng * g - n_in)), constant_values=np.nan).reshape(n_out, ng, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        if asim:
            lo, hi = np.nanmin(G, 2, keepdims=True), np.nanmax(G, 2, keepdims=True)
            lv = 2 ** k - 1
            s = f16((hi - lo) / lv); lo = f16(lo); s[s == 0] = 1.0
            R = lo + np.clip(np.round((G - lo) / s), 0, lv) * s
            byte_kel = 4
        else:
            qm = 2 ** (k - 1) - 1
            s = f16(np.nanmax(np.abs(G), 2, keepdims=True) / qm); s[s == 0] = 1.0
            R = np.clip(np.round(G / s), -qm, qm) * s
            byte_kel = 2
    R = R.reshape(n_out, ng * g)[:, :n_in]
    return R, n_out * n_in * k / 8 + n_out * ng * byte_kel


def terapkan(A, ax, skema):
    """A matriks asli; ax sumbu masukan. Kembalikan (A', byte)."""
    if skema == "f64": return A.copy(), A.size * 8
    if skema == "f32": return A.astype(np.float32).astype(np.float64), A.size * 4
    if skema == "f16": return f16(A), A.size * 2
    if skema == "bf16": return bf16(A), A.size * 2
    m = re.fullmatch(r"i(\d)([sa])(\d+|c)", skema)
    if not m: raise ValueError("skema tak dikenal: " + skema)
    k, asim, g = int(m.group(1)), m.group(2) == "a", 0 if m.group(3) == "c" else int(m.group(3))
    X = A.T if ax == 0 else A
    R, by = kuant_kelompok(X, k, asim, g)
    return (R.T if ax == 0 else R), by


_frek = None
def frek_token(V):
    global _frek
    if _frek is None:
        p = os.path.join(OUT, "frek_token.npy")
        if not os.path.exists(p):
            with open(TOK, "rb") as f:
                assert f.read(8) == b"ALTOKv01"
                _, vs, n = np.frombuffer(f.read(24), "<u8")
            assert vs == V
            t = np.memmap(TOK, dtype="<i4", mode="r", offset=32, shape=(int(n),))
            np.save(p, np.bincount(t, minlength=V).astype(np.int64))
        _frek = np.load(p)
    return _frek


def terapkan_emb_pecah(A, cakup, sA, sB):
    """Baris token tersering (menutup `cakup` kemunculan korpus) pakai sA, sisanya sB; + peta 1 bit/baris."""
    f = frek_token(A.shape[0]); urut = np.argsort(-f, kind="stable")
    n_atas = int(np.searchsorted(np.cumsum(f[urut]) / f.sum(), cakup) + 1)
    atas = np.zeros(A.shape[0], bool); atas[urut[:n_atas]] = True
    R = np.empty_like(A)
    RA, bA = terapkan(A[atas], 1, sA); RB, bB = terapkan(A[~atas], 1, sB)
    R[atas], R[~atas] = RA, RB
    return R, bA + bB + A.shape[0] / 8, n_atas


def bangun(tensor, konf):
    """konf: {kelompok: skema} + 'bawaan'; emb boleh 'pecah:<cakup>:<sA>:<sB>'. Kembalikan (daftar tensor, byte, info)."""
    out, total, info = [], 0.0, {}
    for kel, nama, A, ax in tensor:
        sk = "f16" if kel == "vektor" else konf.get(kel, konf["bawaan"])
        if sk.startswith("pecah:"):
            _, c, sA, sB = sk.split(":")
            R, by, n = terapkan_emb_pecah(A, float(c), sA, sB); info["emb_baris_atas"] = n
        else:
            R, by = terapkan(A, ax, sk)
        out.append(R); total += by
    return out, total, info


def n_param(tensor):
    return sum(A.size for _, _, A, _ in tensor)


# ---------------------------------------------------------------- skor
def gpu_bebas():
    r = subprocess.run(["pgrep", "-f", "train_gpu|latih_sft|latih_dpo"], capture_output=True)
    return r.returncode != 0


def skor(ckpt, data, keluar):
    r = subprocess.run([SKOR, ckpt, data, keluar], capture_output=True, text=True)
    if r.returncode != 0: sys.exit("skor gagal: " + r.stdout + r.stderr)
    return np.loadtxt(keluar, ndmin=2)


def ukur(tensor, kepala, konf, data, nama_skor):
    tmp = os.path.join(OUT, "_sementara.bin")
    T, by, info = bangun(tensor, konf)
    tulis_ckpt(tmp, kepala, T)
    try:
        S = skor(tmp, data, nama_skor)
    finally:
        os.remove(tmp)
    return S, by, info


# ---------------------------------------------------------------- konfigurasi
def kelompok_matriks(tensor):
    k = []
    for kel, _, _, _ in tensor:
        if kel != "vektor" and kel not in k: k.append(kel)
    return k


def konf_dev(tensor):
    K = kelompok_matriks(tensor)
    c = {"asli": {"bawaan": "f64"}}
    for s in ("f32", "f16", "bf16", S8, "i4s64", S4, "i4a32", "i3a32"):
        c["seragam_" + s] = {"bawaan": s}
    for g in K:
        c["sens_" + g] = {"bawaan": "f16", g: S4}
    c["sens8_emb"] = {"bawaan": "f16", "emb": S8}
    for cak in (0.90, 0.95, 0.99):
        for sB in (S4, "i3a64"):
            c["emb_%d_%s" % (round(cak * 100), sB)] = {"bawaan": "f16", "emb": "pecah:%g:%s:%s" % (cak, S8, sB)}
    return c


def rancang_campuran(tensor, H, anggaran):
    """Pilih skema per kelompok: minimkan byte dgn syarat jumlah PERKIRAAN delta dev <= anggaran.
    Perkiraan: delta S4 kelompok g = H['sens_g'] (diukur sendiri-sendiri di atas f16); delta S8 = delta seragam_S8 x porsi param;
    emb juga boleh varian pecah (delta = H['emb_*']); dasar f16 sendiri dianggap delta seragam_f16 (ditambahkan sekali)."""
    K = kelompok_matriks(tensor)
    nP = {g: sum(A.size for kel, _, A, _ in tensor if kel == g) for g in K}
    nM = sum(nP.values())
    d8 = max(H["seragam_" + S8]["delta"], 0.0)
    dasar = max(H["seragam_f16"]["delta"], 0.0)   # sumbangan dasar f16 (sens_* diukur di atas f16)
    pil = {}
    for g in K:
        op = [(S8, d8 * nP[g] / nM, H["seragam_" + S8]["byte"] * nP[g] / nM),   # byte S8 kira-kira proporsional
              (S4, max(H["sens_" + g]["delta"] - dasar, 0.0), None)]
        if g == "emb":
            op += [(H[n]["konf"]["emb"], max(H[n]["delta"] - dasar, 0.0), None) for n in H if n.startswith("emb_")]
        pil[g] = op
    # byte tepat per opsi: bangun hanya kelompok itu
    sub = {}
    for g in K:
        Tg = [t for t in tensor if t[0] == g]
        for i, (sk, d, _) in enumerate(pil[g]):
            _, by, _ = bangun(Tg, {"bawaan": sk})
            pil[g][i] = (sk, d, by)
    terbaik = None
    for kombi in itertools.product(*[range(len(pil[g])) for g in K]):
        d = sum(pil[g][i][1] for g, i in zip(K, kombi))
        if d > anggaran: continue
        by = sum(pil[g][i][2] for g, i in zip(K, kombi))
        if terbaik is None or by < terbaik[0]: terbaik = (by, d, kombi)
    if terbaik is None: return None, None
    konf = {"bawaan": S4}
    for g, i in zip(K, terbaik[2]): konf[g] = pil[g][i][0]
    return konf, terbaik[1]


# ---------------------------------------------------------------- tahap
def muat_json(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def simpan_json(p, d):
    json.dump(d, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


def tahap_dev(a, tensor, kepala):
    pj = os.path.join(OUT, "dev_%s.json" % a.nama); H = muat_json(pj); NP = n_param(tensor)
    def jalan(nama, konf):
        if nama in H: return
        S, by, info = ukur(tensor, kepala, konf, KAP_DEV, os.path.join(OUT, "_dev_skor.txt"))
        loss = S[:, 0].sum() / S[:, 1].sum()
        H[nama] = {"konf": konf, "loss": loss, "byte": by, "byte_param": by / NP, **info}
        H[nama]["delta"] = loss - H["asli"]["loss"] if "asli" in H else 0.0
        simpan_json(pj, H)
        print("  %-22s loss %.5f  delta %+.5f  %.3f byte/param" % (nama, loss, H[nama]["delta"], by / NP), flush=True)
    for n, k in konf_dev(tensor).items():
        jalan(n, k)
    for i, ang in enumerate(ANGGARAN):
        n = "campuran_%d" % i
        if n not in H:
            konf, dprk = rancang_campuran(tensor, H, ang)
            if konf is None: print("  campuran anggaran %g: tak ada kombinasi" % ang); continue
            jalan(n, konf); H[n]["perkiraan"] = dprk; H[n]["anggaran"] = ang; simpan_json(pj, H)
        if H[n]["delta"] <= BATAS: break
    if os.path.exists(os.path.join(OUT, "_dev_skor.txt")): os.remove(os.path.join(OUT, "_dev_skor.txt"))
    laporan_dev(H)


def pilih_ujian(H):
    """Aturan pra-registrasi: f16, S8 seragam, S4 seragam, campuran TERAKHIR yg diukur (yg lolos dev bila ada)."""
    c = {"asli": H["asli"]["konf"], "seragam_f16": H["seragam_f16"]["konf"], "seragam_" + S8: H["seragam_" + S8]["konf"],
         "seragam_" + S4: H["seragam_" + S4]["konf"]}
    cam = [n for n in H if n.startswith("campuran_")]
    if cam: c["campuran"] = H[sorted(cam)[-1]]["konf"]
    return c


def tahap_ujian(a, tensor, kepala):
    import ukur_data_jenuh as J
    pj = os.path.join(OUT, "ujian_%s.json" % a.nama)
    if os.path.exists(pj):
        sys.exit("ujian sudah pernah dijalankan (%s) -- set kontrol hanya dibuka sekali; pakai 'laporan'" % pj)
    H = muat_json(os.path.join(OUT, "dev_%s.json" % a.nama))
    assert "asli" in H, "jalankan tahap dev dulu"
    pm = J.peta(); NP = n_param(tensor); U = {}
    S = {}
    for nama, konf in pilih_ujian(H).items():
        f = os.path.join(OUT, "ujian_%s_%s_skor.txt" % (a.nama, nama))
        S[nama], by, _ = ukur(tensor, kepala, konf, KONTROL, f)
        assert len(S[nama]) == len(pm)
        U[nama] = {"konf": konf, "byte_param": by / NP}
        print("  diskor:", nama, flush=True)
    for kel in ("t4", "t5"):
        idx = [j for j, (_, k) in enumerate(pm) if k == kel]
        conv = sorted({pm[j][0] for j in idx}); pos = {c: i for i, c in enumerate(conv)}
        N = {n: np.zeros(len(conv)) for n in S}; T = np.zeros(len(conv))
        for j in idx:
            T[pos[pm[j][0]]] += S["asli"][j][1]
            for n in S: N[n][pos[pm[j][0]]] += S[n][j][0]
        B = np.random.default_rng(1160).integers(0, len(conv), (5000, len(conv)))
        for n in S:
            dn = N[n] - N["asli"]; bs = np.sort(dn[B].sum(1) / T[B].sum(1))
            U[n][kel] = {"loss": N[n].sum() / T.sum(), "delta": dn.sum() / T.sum(), "ki95": [bs[124], bs[4874]]}
    simpan_json(pj, U)
    laporan_ujian(U)


def laporan_dev(H):
    print("\n== DEV (%s) ==  asli loss %.5f" % (KAP_DEV, H["asli"]["loss"]))
    for n, h in H.items():
        print("  %-22s %+.5f  %.3f byte/param  %5.1f MB%s" % (n, h["delta"], h["byte_param"], h["byte"] / 1e6,
              ("  [emb atas %d baris]" % h["emb_baris_atas"]) if "emb_baris_atas" in h else ""))


def laporan_ujian(U):
    print("\n== UJIAN set kontrol (pra-registrasi: LOLOS bila delta t4 <= +%.3f) ==" % BATAS)
    for n, u in U.items():
        t4, t5 = u["t4"], u["t5"]
        print("  %-14s %.3f byte/param | t4 %.4f %+.4f KI95 [%+.4f, %+.4f] | t5 %+.4f | %s" % (
            n, u["byte_param"], t4["loss"], t4["delta"], t4["ki95"][0], t4["ki95"][1], t5["delta"],
            "LOLOS" if t4["delta"] <= BATAS else "GAGAL"))


def tahap_cek(a, tensor, kepala):
    NP = n_param(tensor)
    T, by, _ = bangun(tensor, {"bawaan": "f64"})
    T = [t if kel != "vektor" else A for t, (kel, _, A, _) in zip(T, tensor)]   # vektor dikembalikan asli utk uji identik
    p = os.path.join(OUT, "_cek.bin"); tulis_ckpt(p, kepala, T)
    sama = open(p, "rb").read() == open(a.ckpt, "rb").read(); os.remove(p)
    print("bolak-balik f64 (vektor asli): identik bit =", sama)
    print("%d param, %d kelompok matriks: %s" % (NP, len(kelompok_matriks(tensor)), " ".join(kelompok_matriks(tensor))))
    for s in ("f32", "f16", "bf16", S8, "i4s64", S4, "i4a32", "i3a32"):
        T, by, _ = bangun(tensor, {"bawaan": s})
        e = [np.linalg.norm(t - A) / np.linalg.norm(A) for t, (kel, _, A, _) in zip(T, tensor) if kel != "vektor"]
        print("  %-6s %.3f byte/param (%5.2f MB) | galat relatif matriks median %.2e maks %.2e" % (
            s, by / NP, by / 1e6, np.median(e), np.max(e)))
    for c in (0.90, 0.95, 0.99):
        emb = [A for kel, _, A, _ in tensor if kel == "emb"][0]
        _, _, n = terapkan_emb_pecah(emb, c, S8, S4)
        print("  emb: %d%% kemunculan token ditutup %d dari %d baris" % (round(c * 100), n, emb.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tahap", choices=("dev", "ujian", "laporan", "cek"))
    ap.add_argument("--ckpt", default="checkpoints/dpo3_k5_L4d356.bin")
    a = ap.parse_args(); a.nama = os.path.splitext(os.path.basename(a.ckpt))[0]
    os.makedirs(OUT, exist_ok=True)
    kepala, tensor = baca_ckpt(a.ckpt)
    if a.tahap == "laporan":
        H = muat_json(os.path.join(OUT, "dev_%s.json" % a.nama)); H and laporan_dev(H)
        U = muat_json(os.path.join(OUT, "ujian_%s.json" % a.nama)); U and laporan_ujian(U)
        return
    if a.tahap == "cek": return tahap_cek(a, tensor, kepala)
    if not gpu_bebas(): sys.exit("GPU dipakai training lain -> batal (jangan dua proses GPU berat sekaligus)")
    (tahap_dev if a.tahap == "dev" else tahap_ujian)(a, tensor, kepala)


if __name__ == "__main__":
    main()
