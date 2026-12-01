"""Korpus TEKS BIASA untuk pretraining prediksi token berikutnya.

KENAPA ADA
----------
Jalur cross-encoder ditutup 21 Sep 2026 sesudah tiga cacat didiagnosis, dua diperbaiki dan
terverifikasi, dan trajektorinya tetap tidak bergerak. Penjelasan yang tersisa: bi-encoder
punya operasi PEMBANDING di dalam arsitekturnya (cosine), sementara cross-encoder harus
MEMPELAJARI cara membandingkan lewat attention -- dan di batang berbobot acak, attention
itu belum berarti apa-apa, jadi tidak ada sinyal awal untuk memulai.

Itu sebabnya cross-encoder di literatur SELALU disetel dari model yang sudah dilatih.
Prasyarat itu tidak pernah ada di proyek ini untuk tugas semantik.

Berkas ini menyiapkan bahan untuk mengujinya: teks biasa yang bisa dimakan
`train_gpu.exe` (prediksi token berikutnya), dibangun dari pasangan dialog yang SAMA yang
dipakai tugas semantik.

PERINGATAN YANG HARUS IKUT DIBACA
--------------------------------
Korpus ini KECIL untuk pretraining: sekitar 4,6 juta token untuk model 1,26 juta parameter.
Pretraining biasanya bekerja karena korpusnya JAUH lebih besar dari data tugasnya; di sini
ia melihat data yang sama yang nanti dipakai lagi. Kemungkinan besar memberi sedikit.

Ia tetap dikerjakan karena MURAH, dan hasil nol pun informatif: kalau batang terlatih di
domain yang SAMA tidak menolong, pretraining di korpus subtitle 660 MB (domain BERBEDA)
punya alasan lebih lemah lagi, dan seluruh jalur bisa ditutup tanpa menghabiskan berjam-jam.

KEBOCORAN -- kenapa diperiksa di sini juga
-------------------------------------------
Kalau pasangan VALIDASI ikut masuk ke pretraining, batang sudah pernah melihat jawabannya
sebelum tugas semantik dimulai, dan seluruh angka sesudahnya menggelembung tanpa satu pun
tanda. Korpus `cocok` lama pernah punya 3,9% kebocoran dan itu menggelembungkan SETIAP
angka ~2 poin sampai ketahuan berhari-hari kemudian.

Pakai: python buat_teks_pretrain.py
"""
import io
import json
import os
import random
import re

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SUMBER_XP = os.path.join(DIR, "xpersona", "Id_persona_train_corrected.json")
UJI_XP = os.path.join(DIR, "xpersona", "Id_persona_split_test_human_annotated.json")
GENERASI = os.path.join(DATA, "gen_gabungan.txt")
KELUAR_TRAIN = os.path.join(DATA, "pretrain_dialog.txt")
KELUAR_VAL = os.path.join(DATA, "pretrain_dialog_val.txt")
PLACEHOLDER = re.compile(r"__[A-Z_]+__")


def muat_xpersona(path):
    d = json.load(io.open(path, encoding="utf-8"))
    out = []
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list) and len(t) == 2:
                q, a = t[0].strip(), t[1].strip()
                if q and a and not PLACEHOLDER.search(q) and not PLACEHOLDER.search(a):
                    out.append((q, a))
    return out


def muat_teks(path):
    pisah = chr(10) + chr(10)
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split(pisah):
        x = [t for t in b.strip().split(chr(10)) if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def main():
    rnd = random.Random(2026)
    xp = muat_xpersona(SUMBER_XP)
    gen = muat_teks(GENERASI)
    uji = muat_xpersona(UJI_XP)
    print("dibaca : XPersona %d, generasi %d, uji %d" % (len(xp), len(gen), len(uji)))

    q_uji = set(q for q, _ in uji)
    a_uji = set(a for _, a in uji)
    n0, n1 = len(xp), len(gen)
    xp = [(q, a) for q, a in xp if q not in q_uji and a not in a_uji]
    gen = [(q, a) for q, a in gen if q not in q_uji and a not in a_uji]
    print("kebocoran: XPersona -%d (%.2f%%), generasi -%d (%.2f%%)"
          % (n0 - len(xp), 100.0 * (n0 - len(xp)) / n0,
             n1 - len(gen), 100.0 * (n1 - len(gen)) / max(1, n1)))

    semua = xp + gen
    rnd.shuffle(semua)

    # Split 95/5. Val pretraining ini BUKAN ujian tugas semantik -- ia cuma untuk
    # memantau perplexity pretraining, dan sengaja diambil dari kolam yang sama.
    batas = int(len(semua) * 0.95)
    for path, bagian in ((KELUAR_TRAIN, semua[:batas]), (KELUAR_VAL, semua[batas:])):
        with io.open(path, "w", encoding="utf-8") as f:
            for q, a in bagian:
                # Tanpa penanda >> / << : tugas semantik memberi urutan token MENTAH ke
                # batang, jadi menambahkan penanda di pretraining akan membuat distribusi
                # token yang dilihat batang berbeda antara kedua tahap.
                f.write(q + "\n" + a + "\n\n")
        mb = os.path.getsize(path) / 1048576.0
        print("ditulis: %s (%d pasangan, %.1f MB)" % (path, len(bagian), mb))


if __name__ == "__main__":
    main()
