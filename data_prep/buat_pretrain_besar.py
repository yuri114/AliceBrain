"""Korpus pretraining BESAR: dialog sedomain (18,7 MB) + subtitle 200 MB.

KENAPA ADA
----------
Sampai 24 Sep, pretraining adalah SATU-SATUNYA tuas yang konsisten bergerak di tugas makna:
ujian 3-kandidat +2,9 (p=0,001), pencarian R@10 3,6 -> 5,1% (p=0,0002), subset jebakan +3,8
(p=0,053, nyaris). Kapasitas, data tugas, pengecoh sulit, cross-encoder -- semuanya nol.

Tapi korpus pretraining-nya cuma 18,7 MB (5,45 juta token). Ini menguji "lebih banyak data
BAHASA": ~64 juta token untuk model 1,26 juta parameter, ~50 token/parameter.

KENAPA SUBTITLE, BUKAN PROSA
----------------------------
Subtitle = register LISAN/percakapan, paling dekat dengan obrolan persona. Prosa 200 MB berita
formal. Pasangan subtitle memang RUSAK (baris N+1 sering bukan jawaban baris N), tapi ablasi
21 Sep menunjukkan +2,9 pretraining datang dari BAHASA, bukan relasi tanya-jawab (jurang
acak-jawaban 0,017-0,020 nats), jadi kerusakan itu tak relevan untuk pretraining.

Korpus "dialog" lain di data/ (train_dialog_besar/_bersih) ternyata subtitle yang sama dalam
format >>/<<, dan train_dialog_besar menulis tiap baris DUA kali -- tidak dipakai.

KENAPA KORPUS SEDOMAIN TETAP DISERTAKAN
---------------------------------------
Pembandingnya batang terbaik sekarang (pretrain_dialog.txt saja, T=64, 4 epoch, ppl 17,4).
Membuang korpus sedomain akan mencampur "data lebih banyak" dengan "kehilangan data sedomain".

JEBAKAN CACHE -- kenapa berkas keluarannya BERNAMA BARU
-------------------------------------------------------
Header cache .tok cuma berisi ukuran sumber + ukuran vocab, dan vocab_wiki serta vocab_cerita
SAMA-SAMA 8.000 token. train_200mb.txt.tok yang ada dibuat dengan vocab_wiki untuk run lama;
memakai train_200mb.txt langsung dengan vocab_cerita akan memuat cache lama DIAM-DIAM, dan
seluruh pretraining berjalan dengan token yang salah. Berkas bernama baru tidak punya cache.

KEBOCORAN
---------
Baris yang SAMA PERSIS dengan ucapan mana pun di ujian (test) atau dev (valid) XPersona
dibuang. Kebanyakan itu ucapan generik ("ya.", "halo") -- bukan kebocoran sungguhan -- tapi
membuangnya murah dan menutup pertanyaannya.

FORMAT: CRLF, sama dengan pretrain_dialog.txt. Validasi pretraining tetap
data/pretrain_dialog_val.txt, supaya ppl-nya sebanding langsung dengan batang lama (17,4).

Pakai: python buat_pretrain_besar.py
"""
import io
import json
import os
import re

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SUMBER_DIALOG = os.path.join(DATA, "pretrain_dialog.txt")
SUMBER_SUB = os.path.join(DATA, "train_200mb.txt")
UJI = os.path.join(DIR, "xpersona", "Id_persona_split_test_human_annotated.json")
DEV = os.path.join(DIR, "xpersona", "Id_persona_split_valid_human_annotated.json")
KELUAR = os.path.join(DATA, "pretrain_besar.txt")
CRLF = "\r\n"


def norm(t):
    return " ".join(t.lower().split())


def ucapan(path):
    d = json.load(io.open(path, encoding="utf-8"))
    out = set()
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list):
                for x in t:
                    if isinstance(x, str) and x.strip():
                        out.add(norm(x))
    return out


def main():
    terlarang = ucapan(UJI) | ucapan(DEV)
    print("ucapan ujian+dev (dinormalkan): %d" % len(terlarang))

    dialog = io.open(SUMBER_DIALOG, encoding="utf-8", newline="").read()
    sub = io.open(SUMBER_SUB, encoding="utf-8", errors="replace").read().splitlines()
    print("sumber: dialog %.1f MB | subtitle %d baris" % (len(dialog.encode("utf-8")) / 1e6, len(sub)))

    simpan, buang, kosong = [], 0, 0
    for b in sub:
        b = b.strip()
        if not b:
            kosong += 1
            continue
        if norm(b) in terlarang:
            buang += 1
            continue
        simpan.append(b)
    print("subtitle: disimpan %d | dibuang (sama dgn ujian/dev) %d (%.3f%%) | kosong %d"
          % (len(simpan), buang, 100.0 * buang / max(1, len(sub)), kosong))

    with io.open(KELUAR, "w", encoding="utf-8", newline="") as f:
        f.write(dialog)
        if not dialog.endswith(CRLF):
            f.write(CRLF)
        f.write(CRLF.join(simpan))
        f.write(CRLF)
    mb = os.path.getsize(KELUAR) / 1e6
    print("ditulis: %s (%.1f MB)" % (KELUAR, mb))
    if os.path.exists(KELUAR + ".tok"):
        print("PERINGATAN: ada cache %s.tok -- hapus sebelum pretraining!" % KELUAR)


if __name__ == "__main__":
    main()
