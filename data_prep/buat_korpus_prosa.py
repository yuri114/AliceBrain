"""Membangun korpus PROSA Indonesia (Wikipedia + berita) sebagai lawan korpus subtitle.

KENAPA ADA
----------
Korpus sekarang (`train_besar.txt`, 659,7 MB subtitle) punya cacat STRUKTURAL, bukan sekadar
mutu rendah: subtitle sistematis membuang rujukannya. "Lihat itu!" -- filmnya menunjukkan apa
"itu", teksnya tidak. Model dilatih menebak kata yang groundingnya tidak pernah diberikan.

Terukur 8 Sep 2026: kepadatan deiksis subtitle 3,96 per 100 kata lawan Wikipedia 1,22 --
3,2x lebih padat menunjuk ke luar dirinya. (Bukti pendukung, bukan bukti: percakapan memang
wajar deiktik. Yang membedakan adalah apakah rujukannya bisa dipulihkan dari teks.)

Dan enam dugaan yang sudah tersingkir untuk batas kemampuan model SEMUANYA mengubah SKALA
(data 500x, ukuran 2,5x, konteks, gradien 12x, kekuatan sinyal, kedalaman). Tidak satu pun
mengubah ISI korpus. Itu sumbu yang belum pernah diuji.

APA YANG SENGAJA TIDAK DIPAKAI
------------------------------
Teks web (FineWeb-2) TIDAK dipakai di korpus ini walaupun volumenya jauh lebih besar.
Terukur: 9,0% dokumen kena penyaring spam judi, dan contoh yang lolos pun berisi spam SEO
("video bokeh", tautan alamat IP) serta potongan hasil scraping yang terpotong.

Memasukkannya berarti mengubah DUA hal sekaligus -- isi korpus DAN kebersihan -- sehingga
hasil yang buruk tidak bisa ditelusuri penyebabnya. Wikipedia dan berita dipilih justru
karena keduanya bersih, jadi yang berbeda dari subtitle betul-betul hanya sifat "makna utuh
di dalam teks".

Kalau sumbu isi terbukti hidup, web bisa ditambahkan belakangan untuk volume -- dengan
penyaring yang saat itu sudah jelas layak dibangun.

REGISTER: JANGAN BERHARAP
-------------------------
Terukur, partikel percakapan per 100 kata: Alice 8,62 | subtitle 0,15 | web 0,17 |
berita 0,10 | Wikipedia 0,00. TIDAK ADA korpus yang mendekati cara Alice bicara, jadi
register bukan alasan memilih sumber mana pun. Register datang dari fine-tuning tahap 2
di data Alice sendiri, dan memang di situlah tempatnya.

VOCAB: TIDAK DILATIH ULANG
--------------------------
`data/vocab_wiki.bpe` memang sudah dilatih di korpus Wikipedia (README baris 185), jadi ia
justru LEBIH cocok untuk korpus ini daripada untuk subtitle yang selama ini memakainya.
Memakai vocab yang sama di kedua sisi juga membuat perbandingannya bersih, dan tidak ada
checkpoint lama yang jadi tidak terbaca.

TAHAN PUTUS
-----------
Jaringan ke HuggingFace di mesin ini terukur lambat dan tidak stabil (300 dokumen = 654
detik, dengan badai `Read timed out` sampai retry ke-5). Maka skrip ini menulis SAMBIL
JALAN dan bisa dijalankan berulang kali: dokumen yang sudah masuk dikenali lewat hash,
jadi menjalankan ulang menambah data baru, bukan menduplikasi.

Pengacakan memakai seed yang berbeda tiap penyambungan, supaya lanjutan menarik dokumen
yang berbeda alih-alih mengulang dari kepala aliran yang sama.

CARA PAKAI
----------
    python buat_korpus_prosa.py              # kumpulkan sampai target, lalu gabung
    python buat_korpus_prosa.py --mb 50      # target lebih kecil untuk uji coba
    python buat_korpus_prosa.py --gabung     # hanya menggabung yang sudah terkumpul
    python buat_korpus_prosa.py --status     # lihat progres tanpa mengunduh apa pun
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)

# Baku HuggingFace 10 detik, dan di jaringan ini itu terlalu pendek -- log pengukuran
# sebelumnya penuh `Read timed out. (read timeout=10)` yang memicu badai retry berlapis.
# Dinaikkan SEBELUM `datasets` diimpor, karena nilainya dibaca saat impor.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

# Dipakai ulang, BUKAN ditulis ulang -- supaya aturan bahasa tidak bisa menyimpang
# antar korpus. (BUANG sengaja TIDAK dipakai: pola www./http/.com di dalamnya masuk akal
# untuk kredit penerjemah subtitle, tapi akan membantai artikel berita yang sah.)
from buat_korpus_sederhana import berbahasa_inggris, HURUF_ID   # noqa: E402

DATA = "../data"
SUMBER = [
    # (nama, config, kolom, porsi target)
    ("wikimedia/wikipedia", "20231101.id", "text", 0.5),
    ("id_newspapers_2018", None, "content", 0.5),
]
# `lightnovel` SENGAJA tidak ada di SUMBER: ia tidak diunduh, melainkan diekstrak dari
# berkas lokal oleh `buat_korpus_ln.py`. Didaftarkan di sini supaya ikut terbaca oleh
# --gabung dan --status, tanpa pernah dicoba di-streaming.
KASAR = {"wikimedia/wikipedia": "_prosa_wiki", "id_newspapers_2018": "_prosa_berita",
         "lightnovel": "_prosa_ln"}

TRAIN_AKHIR = os.path.join(DATA, "train_prosa200.txt")
VAL_AKHIR = os.path.join(DATA, "val_prosa.txt")
PATH_HASH = os.path.join(DATA, ".prosa_hash.txt")
PATH_STATE = os.path.join(DATA, ".prosa_state.json")

# 1 dari 50 dokumen ditahan untuk validasi. Penentuannya lewat hash isi dokumen, jadi
# DETERMINISTIK: dokumen yang sama selalu jatuh ke sisi yang sama walau skrip diulang,
# sehingga penyambungan tidak bisa membocorkan val ke train.
VAL_TIAP = 50

MIN_CHAR = 400          # buang stub; di bawah ini biasanya cuma judul + satu kalimat
MAKS_CHAR = 200000      # buang artikel raksasa (daftar, tabel) yang mendominasi statistik
MIN_RASIO_HURUF = 0.60  # buang halaman yang isinya angka/simbol/tabel
MIN_KALIMAT = 3

KALIMAT = re.compile(r"[.!?]+")
SPASI = re.compile(r"[ \t]+")
BARIS_KOSONG = re.compile(r"\n{2,}")


def bersihkan_dokumen(teks):
    """Rapikan tanpa mengubah isi. Baris kosong di DALAM dokumen dihapus supaya '\\n\\n'
    bisa dipakai sebagai pemisah antar-dokumen yang tidak ambigu."""
    t = teks.replace("\r\n", "\n").replace("\r", "\n")
    t = SPASI.sub(" ", t)
    t = BARIS_KOSONG.sub("\n", t)
    return t.strip()


def layak_dokumen(t):
    """Aturan tingkat DOKUMEN. `layak()` milik korpus subtitle tidak bisa dipakai di sini --
    ia membatasi panjang 8-200 karakter karena dirancang untuk satu baris subtitle, dan itu
    akan mencabik prosa yang median-nya ribuan karakter."""
    n = len(t)
    if n < MIN_CHAR or n > MAKS_CHAR:
        return False
    if len(HURUF_ID.findall(t)) / n < MIN_RASIO_HURUF:
        return False
    if len(KALIMAT.findall(t)) < MIN_KALIMAT:
        return False
    if berbahasa_inggris(t[:1000]):
        return False
    return True


def muat_state():
    if os.path.exists(PATH_STATE):
        try:
            with io.open(PATH_STATE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"byte": {}, "dok": {}, "putaran": 0}


def simpan_state(s):
    with io.open(PATH_STATE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)


def muat_hash():
    lihat = set()
    if os.path.exists(PATH_HASH):
        with io.open(PATH_HASH, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    lihat.add(ln)
    return lihat


def kumpulkan(nama, config, kolom, target_byte, lihat, f_hash, state):
    dasar = KASAR[nama]
    p_train = os.path.join(DATA, dasar + "_train.txt")
    p_val = os.path.join(DATA, dasar + "_val.txt")
    sudah = state["byte"].get(nama, 0)
    if sudah >= target_byte:
        print("  %s: sudah %.1f MB >= target %.1f MB, dilewati"
              % (nama, sudah / 1048576, target_byte / 1048576))
        return 0

    # Seed berbeda tiap penyambungan -> lanjutan menarik dokumen yang berbeda, bukan
    # mengulang kepala aliran yang sama lalu dibuang semua karena hash-nya sudah ada.
    seed = 1000 + state.get("putaran", 0) * 7 + len(nama)
    print("  %s: %.1f/%.1f MB, lanjut (seed acak %d)"
          % (nama, sudah / 1048576, target_byte / 1048576, seed), flush=True)

    # MEMBUKA dataset pun bisa gagal karena jaringan, dan itu justru kegagalan paling
    # sering di mesin ini. Versi pertama skrip ini memanggilnya DI LUAR try, sehingga satu
    # timeout menjatuhkan seluruh proses -- terbukti langsung di uji 3 MB yang pertama.
    from datasets import load_dataset
    ds = None
    for percobaan in range(1, 4):
        try:
            ds = load_dataset(nama, config, split="train", streaming=True)
            # Buffer 400, bukan 1000. Buffer itu harus TERISI PENUH sebelum satu dokumen
            # pun keluar: di Wikipedia yang rata-rata 19,6 KB per artikel, buffer 1000
            # berarti ~19 MB diunduh sebelum satu byte tersimpan -- terukur 425 detik
            # untuk menghasilkan 1,5 MB di uji 3 MB.
            #
            # Buffer besar tidak banyak menolong di sini: `shuffle` juga mengacak URUTAN
            # SHARD (itu yang benar-benar memberi keragaman), penyambungan memakai seed
            # berbeda tiap kali, dan `gabung()` mengacak ulang seluruh dokumen di akhir.
            ds = ds.shuffle(seed=seed, buffer_size=400)
            break
        except Exception as e:
            jeda = 5 * percobaan
            print("    gagal membuka (%s: %s) -- coba lagi %d/3 dalam %d dtk"
                  % (type(e).__name__, str(e)[:80], percobaan, jeda), flush=True)
            if percobaan < 3:
                time.sleep(jeda)
    if ds is None:
        print("  %s: tidak bisa dibuka, DILEWATI (sumber lain tetap dikerjakan)" % nama)
        return 0

    ft = io.open(p_train, "a", encoding="utf-8")
    fv = io.open(p_val, "a", encoding="utf-8")
    ditambah = n_dok = n_tolak = n_ulang = 0
    t0 = time.time()
    try:
        for baris in ds:
            teks = baris.get(kolom) or baris.get("text") or ""
            if not isinstance(teks, str):
                continue
            t = bersihkan_dokumen(teks)
            if not layak_dokumen(t):
                n_tolak += 1
                continue
            h = hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
            if h in lihat:
                n_ulang += 1
                continue
            lihat.add(h)
            f_hash.write(h + "\n")

            ke_val = (int(h[:8], 16) % VAL_TIAP) == 0
            (fv if ke_val else ft).write(t + "\n\n")
            b = len(t.encode("utf-8")) + 2
            ditambah += b
            n_dok += 1
            if n_dok % 200 == 0:
                ft.flush(); fv.flush(); f_hash.flush()
                state["byte"][nama] = sudah + ditambah
                state["dok"][nama] = state["dok"].get(nama, 0) + 200
                simpan_state(state)
                print("    %.1f MB  (%d dok, %d ditolak, %d duplikat, %.0f dtk)"
                      % ((sudah + ditambah) / 1048576, n_dok, n_tolak, n_ulang,
                         time.time() - t0), flush=True)
            if sudah + ditambah >= target_byte:
                break
    except KeyboardInterrupt:
        print("    dihentikan pengguna -- yang sudah terkumpul TETAP tersimpan")
    except Exception as e:
        # Jaringan putus itu WAJAR di mesin ini. Yang sudah ditulis tetap sah;
        # jalankan lagi untuk menyambung.
        print("    terputus (%s: %s) -- jalankan lagi untuk menyambung"
              % (type(e).__name__, str(e)[:100]))
    finally:
        ft.close(); fv.close(); f_hash.flush()
        state["byte"][nama] = sudah + ditambah
        simpan_state(state)
    print("  %s: +%.1f MB kali ini (total %.1f MB)"
          % (nama, ditambah / 1048576, (sudah + ditambah) / 1048576))
    return ditambah


def gabung(maks_mb=None):
    """Selang-seling dokumen antar sumber, bukan menyambung blok per blok.

    Kalau Wikipedia ditaruh utuh lalu berita utuh, potongan validasi dan urutan belajar
    jadi bergantung posisi. train_gpu memang mengacak urutan chunk tiap epoch, tapi
    menyelang-nyeling di sini menghapus kekhawatiran itu sepenuhnya dengan biaya nol."""
    print("\nMenggabung...")
    kelompok = []
    for nama in KASAR:
        for jenis in ("train", "val"):
            p = os.path.join(DATA, KASAR[nama] + "_" + jenis + ".txt")
            if os.path.exists(p):
                kelompok.append((nama, jenis, p))

    for jenis, keluar in (("train", TRAIN_AKHIR), ("val", VAL_AKHIR)):
        dok = []
        for nama, j, p in kelompok:
            if j != jenis:
                continue
            with io.open(p, encoding="utf-8") as f:
                isi = f.read()
            bagian = [d for d in isi.split("\n\n") if d.strip()]
            dok += bagian
            print("  %-28s %s: %d dokumen" % (nama, jenis, len(bagian)))
        if not dok:
            print("  (%s kosong, dilewati)" % jenis)
            continue
        random.Random(42).shuffle(dok)
        # Batas ukuran dipakai supaya percobaan tetap mengubah SATU hal. Pembandingnya
        # (model_sub_data200) dilatih di 200 MB; kalau korpus ini tumbuh jadi 230 MB karena
        # light novel bertambah, yang berbeda bukan cuma ISI tapi juga JUMLAH.
        #
        # Efeknya kemungkinan besar dapat diabaikan -- terukur, data 3,3x lipat cuma memberi
        # -0,3% -- tapi memangkasnya tidak berbiaya, jadi tidak ada alasan membiarkannya.
        #
        # Dipotong SESUDAH diacak, jadi yang terbuang adalah sampel acak lintas sumber dan
        # KOMPOSISINYA TERJAGA. Kalau porsi light novel naik, porsi itu tetap terbawa ke
        # korpus akhir -- yang dibatasi ukurannya, bukan bauran isinya.
        if maks_mb and jenis == "train":
            batas, pakai, terpakai = maks_mb * 1048576, [], 0
            for d in dok:
                b = len(d.encode("utf-8")) + 2
                if terpakai + b > batas:
                    continue
                pakai.append(d)
                terpakai += b
            if len(pakai) < len(dok):
                print("  dibatasi %.0f MB: %d dari %d dokumen dipakai"
                      % (maks_mb, len(pakai), len(dok)))
            dok = pakai
        with io.open(keluar, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(dok) + "\n")
        mb = os.path.getsize(keluar) / 1048576
        print("  -> %s  %.1f MB, %d dokumen" % (keluar, mb, len(dok)))


def status():
    s = muat_state()
    print("Terkumpul sejauh ini:")
    total = 0
    for nama in KASAR:
        b = s["byte"].get(nama, 0)
        total += b
        print("  %-28s %7.1f MB" % (nama, b / 1048576))
    print("  %-28s %7.1f MB" % ("TOTAL", total / 1048576))
    for p in (TRAIN_AKHIR, VAL_AKHIR):
        if os.path.exists(p):
            print("  %s: %.1f MB" % (p, os.path.getsize(p) / 1048576))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=200.0, help="target total (MB)")
    ap.add_argument("--gabung", action="store_true", help="hanya menggabung")
    ap.add_argument("--maks-mb", type=float, default=None,
                    help="batasi ukuran korpus latih (MB); komposisinya tetap terjaga")
    ap.add_argument("--status", action="store_true", help="lihat progres saja")
    a = ap.parse_args()

    if a.status:
        status()
        return
    if a.gabung:
        gabung(a.maks_mb)
        return

    target_total = a.mb * 1048576
    state = muat_state()
    state["putaran"] = state.get("putaran", 0) + 1
    lihat = muat_hash()
    print("Target %.0f MB. Sudah dikenal: %d dokumen.\n" % (a.mb, len(lihat)))

    f_hash = io.open(PATH_HASH, "a", encoding="utf-8")
    try:
        for nama, config, kolom, porsi in SUMBER:
            kumpulkan(nama, config, kolom, target_total * porsi, lihat, f_hash, state)
    finally:
        f_hash.close()
        simpan_state(state)

    total = sum(state["byte"].values())
    print("\nTotal terkumpul: %.1f MB dari target %.0f MB" % (total / 1048576, a.mb))
    if total >= target_total * 0.95:
        gabung(a.maks_mb)
    else:
        print("Belum penuh -- jalankan lagi perintah yang sama untuk menyambung,")
        print("atau `--gabung` kalau mau memakai yang ada sekarang.")


if __name__ == "__main__":
    main()
