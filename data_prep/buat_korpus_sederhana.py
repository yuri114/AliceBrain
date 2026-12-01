"""Membangun korpus Indonesia SEDERHANA dari OpenSubtitles -- uji hipotesis TinyStories.

KENAPA ADA
----------
Sepanjang riwayat proyek, AliceBrain dilatih di Wikipedia dan seluruh usaha masuk ke
arsitektur, hyperparameter, kernel, dan ukuran korpus. Pilihan DATA-nya tidak pernah
dipertanyakan -- ia diwarisi, bukan dipilih.

Padahal Wikipedia adalah target PALING SULIT untuk model kecil: ratusan ribu nama diri,
tanggal, istilah teknis, topik melompat-lompat, kalimat kompleks. Hasilnya di 1,9 juta
parameter memang kata-salad ("Thay Yahatif Ya'ab Adhyai", ppl 80,9).

TinyStories (Microsoft Research, arXiv:2305.07759) menunjukkan yang sebaliknya mungkin:
model DI BAWAH 10 JUTA parameter, bahkan dengan SATU blok transformer, bisa menghasilkan
teks yang fasih dan tata bahasanya nyaris sempurna -- ASAL datanya sederhana dan konsisten.
Di makalah yang sama dicatat model 125 JUTA parameter (GPT-2 small) jarang koheren lebih
dari beberapa kata di teks web umum. Model 10 juta mengalahkan model 125 juta; yang
membedakan DATA, bukan ukuran.

Hipotesis yang diuji di sini: AliceBrain mungkin sudah cukup besar. Datanya yang salah.

KENAPA OPENSUBTITLES
--------------------
Dialog film: kalimat pendek (median 23 karakter), kosakata terbatas, register LISAN --
persis yang dibutuhkan VTuber, dan jauh lebih dekat ke TinyStories daripada ensiklopedia.
Sumber: OPUS OpenSubtitles v2018 monolingual id (217 MB terkompresi).
CATATAN: server OPUS butuh bundel sertifikat `certifi`; trust store bawaan Python menolak.

CARA PAKAI
----------
    python buat_korpus_sederhana.py [train_mb] [val_mb]     default 20 1

CATATAN PERBANDINGAN: perplexity hasil korpus ini TIDAK sebanding dengan 80,9 milik
model Wikipedia -- distribusi ujinya beda. Yang dinilai bukan angkanya, melainkan
apakah teks yang DIHASILKAN berubah dari kata-salad jadi kalimat utuh.
"""
import gzip
import os
import re
import sys

SUMBER = "../data/mentah/opensub_id.txt.gz"
DIR_DATA = "../data"
BARIS_PER_BLOK = 16        # ~1 adegan; blok dipisah "\n\n" seperti korpus lama

# Baris yang dibuang: kredit penerjemah, tag HTML, papan nama, dsb.
BUANG = re.compile(
    r"(subtitle|subtitles|diterjemahkan|penerjemah|translated|resync|encoded|"
    r"www\.|http|\.com|\.net|opensubtitles|idfl|lebahganteng|sub by|by\s+\w+\d)",
    re.I)
TAG = re.compile(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]")
HURUF_ID = re.compile(r"[a-zA-Z]")

# Berkas OpenSubtitles "id" memuat baris yang BELUM DITERJEMAHKAN -- terukur 0,34%
# dari korpus, sebagian besar lirik lagu yang berulang. Porsinya kecil tapi
# pengaruhnya di keluaran tidak proporsional: model sub20 sempat menghasilkan
# "lt Whitebeater me!" dan "is it up ibumu!". Baris berbahasa Inggris disaring
# lewat kata fungsi -- cara paling murah yang tidak butuh pustaka deteksi bahasa.
KATA_EN = {"the","is","are","was","were","this","that","with","from","have","has",
           "will","would","your","they","them","their","what","when","where","which",
           "there","you","and","for","not","but","all","can","don't","doesn't","didn't",
           "i'm","it's","she","he","we","my","me","our","who","how","why","been","just"}
KATA_ID = {"yang","dan","di","itu","ini","tidak","aku","kamu","kau","saya","ke","dari",
           "untuk","dengan","akan","sudah","bisa","ada","apa","kita","dia","nya","tak",
           "pada","juga","saja","kalau","atau","seperti","mereka","kami","adalah"}


def berbahasa_inggris(b: str) -> bool:
    k = re.findall(r"[a-z']+", b.lower())
    if len(k) < 3:
        return False
    en = sum(1 for w in k if w in KATA_EN)
    idn = sum(1 for w in k if w in KATA_ID)
    return en / len(k) >= 0.25 and idn == 0


def bersihkan(baris: str) -> str:
    b = TAG.sub(" ", baris).strip()
    b = re.sub(r"^[-–—]\s*", "", b)          # penanda ganti pembicara di awal baris
    b = re.sub(r"\s+", " ", b).strip()
    return b


def layak(b: str) -> bool:
    if len(b) < 8 or len(b) > 200:
        return False
    if BUANG.search(b):
        return False
    huruf = len(HURUF_ID.findall(b))
    if huruf < 5 or huruf / len(b) < 0.5:     # buang baris yang isinya angka/simbol
        return False
    if b.isupper() and len(b) > 20:           # papan nama / teriakan kredit
        return False
    if berbahasa_inggris(b):                  # baris belum diterjemahkan
        return False
    return True


def main():
    train_mb = float(sys.argv[1]) if len(sys.argv) >= 2 else 20.0
    val_mb = float(sys.argv[2]) if len(sys.argv) >= 3 else 1.0
    if not os.path.exists(SUMBER):
        raise SystemExit("sumber tidak ada: %s -- unduh dulu dari OPUS." % SUMBER)

    target_train = int(train_mb * 1024 * 1024)
    target_val = int(val_mb * 1024 * 1024)
    p_train = DIR_DATA + "/train_sederhana.txt"
    p_val = DIR_DATA + "/val_sederhana.txt"

    print("target: train %.0f MB, val %.0f MB" % (train_mb, val_mb))
    print("blok = %d baris berurutan (satu adegan), dipisah baris kosong\n" % BARIS_PER_BLOK)

    # VALIDASI DIAMBIL DI DEPAN, train SESUDAHNYA -- keduanya dari file yang sama tapi
    # bagian yang TIDAK beririsan. Subtitle berurutan per film, jadi memisahkan di satu
    # titik berarti val berisi film-film yang berbeda dari train: tidak ada kebocoran
    # dialog yang sama, dan tidak ada film yang setengah di train setengah di val.
    ft = open(p_train, "w", encoding="utf-8")
    fv = open(p_val, "w", encoding="utf-8")
    byte_v = byte_t = 0
    n_blok_v = n_blok_t = 0
    dibuang = dipakai = 0
    blok = []

    with gzip.open(SUMBER, "rt", encoding="utf-8", errors="replace") as f:
        for baris in f:
            b = bersihkan(baris)
            if not layak(b):
                dibuang += 1
                continue
            dipakai += 1
            blok.append(b)
            if len(blok) < BARIS_PER_BLOK:
                continue
            teks = "\n".join(blok) + "\n\n"
            blok = []
            n = len(teks.encode("utf-8"))
            if byte_v < target_val:
                fv.write(teks); byte_v += n; n_blok_v += 1
            elif byte_t < target_train:
                ft.write(teks); byte_t += n; n_blok_t += 1
                if n_blok_t % 20000 == 0:
                    print("  train %.1f MB..." % (byte_t / 1048576), flush=True)
            else:
                break
    ft.close(); fv.close()

    print()
    print("Validasi : %6.2f MB, %6d blok -> %s" % (byte_v / 1048576, n_blok_v, p_val))
    print("Train    : %6.2f MB, %6d blok -> %s" % (byte_t / 1048576, n_blok_t, p_train))
    print("Baris    : %d dipakai, %d dibuang (%.1f%% tersaring)"
          % (dipakai, dibuang, 100 * dibuang / max(1, dipakai + dibuang)))
    print("           (termasuk penyaring bahasa Inggris -- lihat berbahasa_inggris())")
    print()
    print("Contoh isi train (blok pertama):")
    with open(p_train, encoding="utf-8") as f:
        for i, b in enumerate(f):
            if i >= 8: break
            print("  " + b.rstrip())


if __name__ == "__main__":
    main()
