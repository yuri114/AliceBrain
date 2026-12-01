"""Membangun korpus CERITA PENDEK UTUH bahasa Indonesia dari TinyStories.

KENAPA ADA
----------
Sepuluh dugaan sudah tersingkir di proyek ini dan tidak satu pun menyentuh MAKNA. Model
menghasilkan kalimat yang tata bahasanya benar, katanya nyata, tapi isinya tidak nyambung --
di semua ukuran (352 rb sampai 7,3 juta parameter), semua korpus, semua kedalaman.

TinyStories (arXiv:2305.07759) menunjukkan model DI BAWAH 10 JUTA parameter, bahkan dengan
satu blok transformer, BISA menghasilkan teks yang koheren -- asal datanya sederhana dan
konsisten. Model AliceBrain sudah berada di kelas ukuran itu. Yang belum pernah kita punya
adalah datanya.

APA YANG SUDAH DICOBA DAN GAGAL
-------------------------------
1. `buat_korpus_sederhana.py` (OpenSubtitles) menyebut hipotesis TinyStories dengan tepat,
   tapi subtitle cuma menirukan "kalimat pendek" -- BUKAN "dunia kecil". Ribuan film,
   ribuan dunia tak berhubungan, kosakata tak terbatas.
2. Korpus light novel memperburuk sumbu itu: 297 volume, ratusan tokoh, nama fantasi.
3. Uji ukuran dunia (13 Sep 2026, `dunia_satu` lawan `dunia_banyak`): satu seri Date A Live
   lawan 270 seri lain, token disamakan (1,97 juta lawan 1,98 juta), arsitektur identik.
   Hasilnya SERI -- 12,5% lawan 13,7% kata karangan, selisih di dalam derau ~2 poin.
   Penyalinan verbatim NOL di kedua arm, jadi perbandingannya sah.

Vonis dari nomor 3: mengecilkan dunia SAJA tidak cukup. Dari empat properti TinyStories,
percobaan itu cuma menirukan satu.

  | properti TinyStories                    | ditiru? |
  | dunia kecil & konsisten                 | YA      |
  | kosakata dibatasi ~1.500 kata           | tidak   |
  | cerita UTUH di dalam jendela model      | TIDAK   |
  | sebab-akibat sederhana                  | tidak   |

Yang paling mungkin menentukan justru yang tidak tertiru: **cerita yang selesai di dalam
jendela yang bisa dilihat model**. Satu volume light novel ratusan ribu kata; model cuma
melihat 128 token. Ia tidak pernah melihat satu pun cerita dari awal sampai akhir.

Satu cerita TinyStories rata-rata 155 kata, kira-kira 300-400 token Indonesia -- yaitu 2-3
jendela. Model akhirnya melihat sebab BERTEMU akibat di dalam jangkauannya.

KENAPA DITERJEMAHKAN, BUKAN DIBANGKITKAN
----------------------------------------
Membangkitkan sendiri dengan Gemma2 menghasilkan bahasa yang lebih alami, tapi di GPU ini
hitungannya hari, bukan jam. Menerjemahkan mempertahankan properti yang MENENTUKAN --
cerita utuh, dunia kecil, sebab-akibat sederhana -- karena ketiganya ada di STRUKTUR, bukan
di kata, jadi selamat melewati penerjemahan. Kosakata terbatasnya ikut selamat sebagian.

Yang TIDAK selamat: keketatan kosakata (1.500 kata Inggris tidak memetakan ke 1.500 kata
Indonesia) dan kealamian idiom. Itu diterima sebagai harga, dan dicatat supaya hasilnya
tidak dibaca lebih kuat daripada yang sebenarnya.

TAHAN PUTUS
-----------
Pekerjaan ini berjam-jam. `buat_korpus_prosa.py` dulu kehilangan SELURUH hasil karena satu
timeout di tengah jalan. Di sini: keluaran ditulis TAMBAH (append) tiap batch dan di-flush,
posisi terakhir disimpan di berkas state, dan menjalankan ulang MELANJUTKAN -- bukan
mengulang. Berkas state memuat jumlah cerita yang sudah selesai, jadi tidak ada cerita yang
tertulis dua kali.

CARA PAKAI
----------
    python buat_korpus_cerita.py --target-cerita 100000
    python buat_korpus_cerita.py --target-cerita 100000    # jalankan lagi = melanjutkan
"""
import argparse
import io
import json
import os
import re
import sys
import time

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(AKAR, "data")
KELUAR_TRAIN = os.path.join(DATA, "train_cerita.txt")
KELUAR_VAL = os.path.join(DATA, "val_cerita.txt")
STATE = os.path.join(DATA, "_cerita_state.json")

# Satu dari sekian cerita ditahan untuk validasi. Ditahan per CERITA UTUH, bukan per
# potongan -- sama seperti korpus LN menahan per volume utuh. Kalau ditahan per potongan,
# separuh cerita yang sama muncul di train dan separuh di val, dan val jadi bocor.
VAL_TIAP = 50

MODEL = "facebook/nllb-200-distilled-600M"


def kalimat_dari(teks):
    """Memecah cerita jadi kalimat.

    NLLB diterjemahkan per KALIMAT, bukan per cerita: model seq2seq punya batas panjang
    dan mutunya turun tajam di masukan panjang -- gejalanya kalimat terakhir hilang atau
    berulang. Memecah dulu membuat tiap potongan pendek dan seragam, sekaligus membuat
    batching jauh lebih efisien karena panjangnya mirip.
    """
    teks = re.sub(r"\s+", " ", teks.strip())
    kal = re.split(r"(?<=[.!?\"])\s+", teks)
    return [k.strip() for k in kal if k.strip()]


def muat_state():
    if os.path.exists(STATE):
        try:
            return json.load(io.open(STATE, encoding="utf-8"))
        except Exception:
            pass
    return {"selesai": 0, "byte_train": 0, "byte_val": 0}


def simpan_state(s):
    # Ditulis lewat berkas sementara lalu di-rename, supaya proses yang mati di tengah
    # penulisan tidak meninggalkan state rusak yang bikin seluruh pekerjaan diulang.
    tmp = STATE + ".tmp"
    json.dump(s, io.open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-cerita", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=128,
                    help="kalimat per batch GPU. 128 TERUKUR optimal di RTX 3060 ini: "
                         "32->37,1  64->53,0  128->74,3  192->49,6 kalimat/detik. "
                         "Di atas 128 throughput JATUH -- padding terbuang makin banyak")
    ap.add_argument("--maks-token", type=int, default=160)
    a = ap.parse_args()

    os.environ.setdefault("HF_HOME", "D:/Project Pribadi/.cache_hf")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    st = muat_state()
    mulai = st["selesai"]
    print("Target   : %s cerita" % format(a.target_cerita, ","))
    if mulai:
        print("MELANJUTKAN dari cerita ke-%s (train %.1f MB, val %.1f MB sudah ada)"
              % (format(mulai, ","), st["byte_train"] / 1048576, st["byte_val"] / 1048576))
    if mulai >= a.target_cerita:
        print("Sudah mencapai target. Tidak ada yang dikerjakan.")
        return

    print("Memuat %s ..." % MODEL, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
    mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    id_ind = tok.convert_tokens_to_ids("ind_Latn")
    print("Siap. GPU:", torch.cuda.get_device_name(0), flush=True)

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    ft = io.open(KELUAR_TRAIN, "a", encoding="utf-8", newline="\n")
    fv = io.open(KELUAR_VAL, "a", encoding="utf-8", newline="\n")
    t0 = time.time()
    n = 0                      # nomor cerita dari awal dataset (untuk melewati yang sudah)
    antre = []                 # (indeks_cerita, indeks_kalimat, kalimat)
    simpanan = {}              # indeks_cerita -> {indeks_kalimat: terjemahan}
    jumlah_kal = {}            # indeks_cerita -> berapa kalimat
    selesai = mulai

    def terjemahkan(batch):
        with torch.inference_mode():
            b = tok([x[2] for x in batch], return_tensors="pt", padding=True,
                    truncation=True, max_length=a.maks_token).to("cuda")
            out = mdl.generate(**b, forced_bos_token_id=id_ind,
                               max_new_tokens=a.maks_token, num_beams=1)
        return tok.batch_decode(out, skip_special_tokens=True)

    def tulis_yang_utuh():
        """Menulis cerita yang SELURUH kalimatnya sudah kembali dari GPU.

        Cerita ditulis utuh atau tidak sama sekali -- separuh cerita di korpus akan
        merusak justru properti yang sedang diuji.
        """
        nonlocal selesai
        for idx in sorted(list(simpanan.keys())):
            if len(simpanan[idx]) != jumlah_kal[idx]:
                continue
            teks = " ".join(simpanan[idx][i] for i in range(jumlah_kal[idx]))
            del simpanan[idx], jumlah_kal[idx]
            b = len(teks.encode("utf-8")) + 2
            if idx % VAL_TIAP == 0:
                fv.write(teks + "\n\n"); st["byte_val"] += b
            else:
                ft.write(teks + "\n\n"); st["byte_train"] += b
            selesai += 1

    try:
        for contoh in ds:
            if n < mulai:
                n += 1
                continue
            if n >= a.target_cerita:
                break
            kal = kalimat_dari(contoh["text"])
            if not kal:
                n += 1
                continue
            jumlah_kal[n] = len(kal)
            simpanan[n] = {}
            for i, k in enumerate(kal):
                antre.append((n, i, k))
            n += 1

            while len(antre) >= a.batch:
                batch, antre[:] = antre[:a.batch], antre[a.batch:]
                for (idx, i, _), hasil in zip(batch, terjemahkan(batch)):
                    simpanan[idx][i] = hasil
                tulis_yang_utuh()
                if selesai % 500 < 50:
                    ft.flush(); fv.flush()
                    st["selesai"] = selesai
                    simpan_state(st)
                    laju = (selesai - mulai) / max(1e-9, time.time() - t0)
                    sisa = (a.target_cerita - selesai) / max(1e-9, laju)
                    print("  %s/%s cerita | train %.1f MB | %.1f cerita/dtk | sisa ~%.1f jam"
                          % (format(selesai, ","), format(a.target_cerita, ","),
                             st["byte_train"] / 1048576, laju, sisa / 3600), flush=True)

        # sisa antrean
        while antre:
            batch, antre[:] = antre[:a.batch], antre[a.batch:]
            for (idx, i, _), hasil in zip(batch, terjemahkan(batch)):
                simpanan[idx][i] = hasil
        tulis_yang_utuh()
    finally:
        ft.flush(); fv.flush(); ft.close(); fv.close()
        st["selesai"] = selesai
        simpan_state(st)

    print("\n--- HASIL ---")
    print("  cerita selesai : %s" % format(selesai, ","))
    print("  train          : %.1f MB (%s)" % (st["byte_train"] / 1048576, KELUAR_TRAIN))
    print("  val            : %.1f MB (%s)" % (st["byte_val"] / 1048576, KELUAR_VAL))
    print("  waktu          : %.1f jam" % ((time.time() - t0) / 3600))


if __name__ == "__main__":
    main()
