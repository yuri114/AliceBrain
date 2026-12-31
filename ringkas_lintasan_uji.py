"""Ringkas lintasan uji algoritma (26 Des 2026). Aturan = HASIL_EKSPERIMEN.md "PRA-REGISTRASI LINTASAN UJI ALGORITMA".

Pakai: python ringkas_lintasan_uji.py [--lr-dasar 0012] [--ambang <angka>]
  Membaca log_lu_*.txt (ditulis jalankan_lintasan_uji.sh). Nama run: <ukuran>_<varian>_s<seed>, mis. d356_lr0012_s1337.
  - Baseline ukuran X = varian lr<LR dasar>; SD = simpangan baku val akhir semua seed baseline yang selesai.
  - AMBANG = max(0,010; 2 x SD d356). Sesudah A0, angkanya DIKUNCI di HASIL_EKSPERIMEN.md lalu diberikan lewat --ambang
    supaya tidak bergeser saat seed baseline bertambah.
  - Varian lain dibandingkan BERPASANGAN per seed dgn baseline seed yang sama:
      MENANG = rata-rata beda < -AMBANG DAN semua pasang membaik; KALAH = rata-rata > +AMBANG; selain itu SERI.
    Cek LR (varian lrXXXX lain, 1 seed) memakai aturan yang sama: ganti LR dasar hanya bila MENANG.
  - Waktu GPU setara: kandidat yang lebih cepat dibandingkan dgn baseline di fraksi r, nama varian lr<LR>f<r 4 digit>
    (mis. lr0012f0953 = fraksi=0.953). Pasangan kandidat -> baseline diatur di PEMBANDING di bawah. Baseline-fraksi sendiri
    bukan kandidat: hanya dicetak sebagai info (beda lawan baseline penuh).
"""
import argparse
import glob
import re
import statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--lr-dasar", default="0012")
ap.add_argument("--ambang", type=float, default=None)
a = ap.parse_args()

runs = {}
for p in sorted(glob.glob("log_lu_*.txt")):
    nama = p[len("log_lu_"):-len(".txt")]
    m = re.match(r"(d\d+)_(.+)_s(\d+)$", nama)
    if not m:
        continue
    teks = open(p, encoding="utf-8", errors="replace").read()
    val = re.findall(r"loss validasi=([\d.]+)", teks)
    versi = re.findall(r"versi exe: (\S+)", teks)
    runs[nama] = dict(ukuran=m.group(1), varian=m.group(2), seed=int(m.group(3)), selesai="=== Selesai ===" in teks,
                      val=float(val[-1]) if val else None, versi=versi[-1] if versi else "?")

print("== run")
for n, r in runs.items():
    st_ = "selesai" if r["selesai"] else "BELUM SELESAI"
    print("  %-26s val %-8s %-14s exe %s" % (n, "%.4f" % r["val"] if r["val"] is not None else "-", st_, r["versi"]))

kel = defaultdict(dict)   # (ukuran, varian) -> seed -> val (hanya yang selesai)
for r in runs.values():
    if r["selesai"] and r["val"] is not None:
        kel[(r["ukuran"], r["varian"])][r["seed"]] = r["val"]

dasar = "lr" + a.lr_dasar
# kandidat -> varian baseline pembandingnya (bawaan: baseline penuh lr<LR dasar>)
PEMBANDING = {
    "a1d352": dasar + "f0953",   # A1 d_head 89->88; r bench 220 W = 0,953 (27 Des)
}
# Run INFO (bukan kandidat, tak diberi putusan): dicetak bedanya saja.
INFO = {
    "a5muonpenuh": "info: Muon token-setara, waktu GPU 1,465x -- bukan putusan",   # A5 (31 Des)
}
sd = {}
for (uk, var), d in sorted(kel.items()):
    if var == dasar and len(d) >= 2:
        sd[uk] = st.stdev(d.values())
        print("== baseline %s %s: %d seed, rata %.4f, SD %.4f" % (uk, var, len(d), st.mean(d.values()), sd[uk]))
if a.ambang is not None:
    ambang, sumber = a.ambang, "dikunci (--ambang)"
elif "d356" in sd:
    ambang, sumber = max(0.010, 2 * sd["d356"]), "max(0,010; 2 x SD d356) -- BELUM dikunci"
else:
    ambang, sumber = None, "belum bisa dihitung (butuh >= 2 seed baseline d356)"
print("== AMBANG: %s  [%s]" % ("%.4f" % ambang if ambang is not None else "-", sumber))

print("== perbandingan berpasangan (varian - baseline %s, seed sama)" % dasar)
for (uk, var), d in sorted(kel.items()):
    if var == dasar:
        continue
    bf = re.fullmatch(re.escape(dasar) + r"f\d+", var) is not None   # baseline di fraksi r: info saja
    pemb = dasar if bf else PEMBANDING.get(var, dasar)
    b = kel.get((uk, pemb), {})
    pas = [(s, d[s] - b[s]) for s in sorted(d) if s in b]
    if not pas:
        print("  %s %-14s belum ada pasangan baseline (%s)" % (uk, var, pemb))
        continue
    rata = st.mean(x for _, x in pas)
    cek_lr = re.fullmatch(r"lr\d+", var) is not None   # cek LR baseline (d356 & d232): cukup 1 seed (seed 1337)
    if bf:
        put = "(info: baseline fraksi lawan baseline penuh, bukan kandidat)"
    elif var in INFO:
        put = "(%s)" % INFO[var]
    elif ambang is None:
        put = "(ambang belum ada)"
    elif not cek_lr and len(pas) < 2:
        put = "(menunggu seed kedua; kandidat wajib 2 seed berpasangan)"
    elif rata < -ambang and all(x < 0 for _, x in pas):
        put = "MENANG"
    elif rata > ambang:
        put = "KALAH"
    else:
        put = "SERI"
    if pemb != dasar:
        var = "%s vs %s" % (var, pemb)
    print("  %s %-14s %s | rata %+.4f -> %s" % (uk, var, " ".join("s%d %+.4f" % (s, x) for s, x in pas), rata, put))
