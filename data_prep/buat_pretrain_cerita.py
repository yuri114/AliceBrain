"""Korpus pretraining KOHEREN: dialog sedomain (18,7 MB) + cerita utuh (46,8 MB).

KENAPA ADA -- dan kenapa bukan subtitle
---------------------------------------
Versi pertama rencana ini memakai subtitle 200 MB (buat_pretrain_besar.py). Ditolak SEBELUM
dijalankan (24 Sep), atas keberatan user bahwa subtitle "kurang baik". Keberatannya benar,
dengan alasan yang terukur di proyek ini:
  - subtitle tak punya kesinambungan antarbaris (potongan adegan, lompat antartokoh);
  - domainnya jauh (film) dan porsinya 92% -- kapasitas model kecil habis di bahasa film;
  - sudah jenuh sebagai data: 200 -> 660 MB subtitle cuma -0,3% (5 Sep).
Alasan LAMA menolak subtitle (pasangan tanya-jawab rusak) justru TIDAK berlaku untuk
pretraining (ablasi 21 Sep) -- yang berlaku adalah tiga alasan di atas.

Cerita utuh (train_cerita.txt, terjemahan TinyStories) adalah korpus yang memberi terobosan
14 Sep: kata karangan 11,4% -> 4,7%, rujukan bertahan lintas kalimat. Dan vocab_cerita.bpe
yang dipakai tugas semantik dilatih untuk korpus ini.

PERTANYAAN YANG DIUJI: apakah bahasa yang KOHEREN menggerakkan makna -- bukan sekadar
"lebih banyak bahasa". Kelemahan yang diketahui: bahasanya sederhana (cerita anak) dan
bentuknya narasi, bukan obrolan.

URUTAN YANG DISEPAKATI: generasi dialog tambahan (~30-80 batch) DITUNDA sampai run ini
menunjukkan bahwa bahasa koheren memang tuasnya. Kalau nol, generasi itu tak perlu dibayar.

FORMAT: CRLF, sama dengan pretrain_dialog.txt. Satu cerita per baris, cerita dipisah baris
kosong (struktur asli dipertahankan). Nama keluaran BARU -> tak ada cache .tok lama yang bisa
tertukar (vocab_wiki dan vocab_cerita sama-sama 8.000 token; header cache tak membedakannya).

KEBOCORAN: baris yang sama persis dengan ucapan ujian/dev XPersona dibuang (aturan sama
dengan buat_pretrain_besar.py).

Pakai: python buat_pretrain_cerita.py
"""
import io
import os

from buat_pretrain_besar import DATA, DEV, SUMBER_DIALOG, UJI, norm, ucapan

SUMBER_CERITA = os.path.join(DATA, "train_cerita.txt")
KELUAR = os.path.join(DATA, "pretrain_cerita.txt")
CRLF = "\r\n"


def main():
    terlarang = ucapan(UJI) | ucapan(DEV)
    dialog = io.open(SUMBER_DIALOG, encoding="utf-8", newline="").read()
    mentah = io.open(SUMBER_CERITA, encoding="utf-8", errors="replace").read()
    cerita = [c.strip() for c in mentah.split("\n\n") if c.strip()]

    simpan = [c for c in cerita if norm(c) not in terlarang]
    print("cerita: %d | dibuang (sama dgn ujian/dev) %d" % (len(cerita), len(cerita) - len(simpan)))

    with io.open(KELUAR, "w", encoding="utf-8", newline="") as f:
        f.write(dialog)
        if not dialog.endswith(CRLF + CRLF):
            f.write(CRLF if dialog.endswith(CRLF) else CRLF + CRLF)
        # Baris baru DI DALAM satu cerita (kalau ada) diganti spasi, supaya pemisah baris
        # kosong tetap satu-satunya batas antarcerita.
        f.write((CRLF + CRLF).join(" ".join(c.split("\n")) for c in simpan))
        f.write(CRLF)

    d = open(KELUAR, "rb").read()
    print("ditulis: %s (%.1f MB) | CRLF %d | LF yatim %d"
          % (KELUAR, len(d) / 1e6, d.count(b"\r\n"), d.count(b"\n") - d.count(b"\r\n")))
    porsi = len(dialog.encode("utf-8")) / float(len(d))
    print("porsi: dialog %.1f%% | cerita %.1f%%" % (100 * porsi, 100 * (1 - porsi)))
    if os.path.exists(KELUAR + ".tok"):
        print("PERINGATAN: ada cache %s.tok -- hapus sebelum pretraining!" % KELUAR)


if __name__ == "__main__":
    main()
