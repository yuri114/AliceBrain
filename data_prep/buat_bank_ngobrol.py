"""Membangun BANK KALIMAT ngobrol Alice, dikelompokkan per MAKSUD percakapan.

KENAPA BEGINI RANCANGANNYA
---------------------------
Jalur `ngobrol` satu-satunya yang belum tuntas: rutenya 100% benar dan tag emosinya tepat,
tapi ucapannya dikarang dan hasilnya rusak ("aku lagi sedih" -> "kalo lama gak ditemukan
dong").

Rangkaian uji 3-7 Sep 2026 menetapkan batas yang tegas:
    SATU teks -> label        : 99%   (perutean, emosi, format)
    DUA teks  -> dibandingkan : acak, di SEMUA konfigurasi
Enam dugaan disingkirkan satu per satu (data 500x, ukuran 2,5x, konteks, gradien 12x,
kekuatan sinyal, kedalaman). Jadi memilih kalimat lewat PENCOCOKAN kandidat mustahil --
`alicebrain2` yang mencoba itu cuma 40% lawan acak 33%.

Maka banknya dipilih lewat KLASIFIKASI: model mengeluarkan MAKSUD percakapan (satu teks ->
satu label, kemampuan yang terbukti), lalu KODE mengambil kalimat dari bank maksud itu.
Persis pola yang sudah bekerja untuk perutean.

DUA TAHAP: SUBJEK DULU, BARU MAKSUD
------------------------------------
Versi pertama mencocokkan kata kunci di mana saja dan langsung salah: "kamu capek gak?"
masuk ke `curhat_lelah` bersama "aku capek banget", sehingga banknya berisi jawaban untuk
pertanyaan yang berbeda. Kalau dipakai saat berjalan, Alice menjawab ngawur -- bukan cacat
kosmetik, tapi langsung merusak keluaran.

Data mendukung pemisahan ini: dari 1.470 pesan, "aku" membuka 523 (36%) dan "kamu" 326
(22%). Jadi subjeknya ditentukan lebih dulu, baru maksud di dalam rumpun itu.

Aturannya SENGAJA sederhana dan bisa dibaca. Sebaran dan contoh per maksud dicetak supaya
kualitas pelabelan TERLIHAT, bukan diasumsikan -- itu satu-satunya cara tahu banknya layak
dipakai atau tidak.

CARA PAKAI
----------
    python buat_bank_ngobrol.py
"""
import collections
import json
import os
import re

SUMBER = ["../../Project Alice/dataset/final/train.jsonl",
          "../../Project Alice/dataset/final/val.jsonl"]
KELUAR = "../data/bank_ngobrol.json"

# Pesan milik rute spesialis -- bukan bahan bank ngobrol.
BUKAN_NGOBROL = re.compile(
    r"User minta ini:|keluarkan SATU JSON|^berapa |^hitung |^kode |script |fungsi .*(python|java)",
    re.I)

# Jawaban yang menyebut domain spesialis TIDAK boleh masuk bank ngobrol -- ia ditulis untuk
# konteks math/kode dan akan terdengar ngawur kalau dipakai membalas obrolan biasa.
# (Versi pertama meloloskan "itungan segampang itu mah receh buat aku" ke bucket `pujian`.)
JAWABAN_DOMAIN = re.compile(r"itung|hitung|angka|kode|script|fungsi|error|rumus|file", re.I)

TENTANG_ALICE = re.compile(r"\bkamu\b|\bkau\b", re.I)
TENTANG_DIRI = re.compile(r"\baku\b|\bgue\b|\bsaya\b", re.I)

MAKSUD_ALICE = [                       # pengguna bertanya/bicara TENTANG Alice
    ("pujian",          r"keren|pinter|hebat|paling ngerti|baik banget|asik|lucu|makasih"),
    ("tanya_perasaan",  r"ngerasa|kesepian|bosen|sedih|seneng|capek|takut|kangen"),
    ("tanya_kemampuan", r"bisa|mampu|belajar|inget|ingat|paham|ngerti"),
    ("tanya_diri",      r"siapa|nama|umur|suka apa|hobi|versi kamu|kamu itu|kamu tuh"),
    ("tanya_alice",     r"."),         # penampung rumpun "kamu"
]
MAKSUD_USER = [                        # pengguna bercerita TENTANG DIRINYA
    ("curhat_berat",   r"sedih|nangis|kehilangan|insecure|gagal|kecewa|cemas|khawatir|"
                       r"nyesel|menyesal|putus asa|hampa|kesepian|sendirian|down|berat"),
    ("curhat_lelah",   r"capek|lelah|ngantuk|burnout|kewalahan|gak kuat|nyerah|males|jenuh"),
    ("keluhan_orang",  r"temen|teman|anggota|kelompok|atasan|bos|orang tua|ortu|pasangan|"
                       r"nyalahin|dimarahin"),
    ("minta_saran",    r"bingung|gimana ya|harus gimana|saran|mending|pilih yang"),
    ("cerita_senang",  r"seneng|senang|bahagia|lega|akhirnya|berhasil|lulus|dapet|menang|bangga"),
    ("cerita_biasa",   r"."),          # penampung rumpun "aku"
]
MAKSUD_UMUM = [
    ("sapa",  r"^(halo|hai|hei|pagi|siang|sore|malam|assalam)"),
    ("pamit", r"bye|dadah|tidur dulu|off dulu|cabut|pamit|sampai jumpa"),
]

URUTAN = ([n for n, _ in MAKSUD_UMUM] + [n for n, _ in MAKSUD_ALICE]
          + [n for n, _ in MAKSUD_USER] + ["lainnya"])


def klasifikasi(q):
    """Sapaan/pamit dulu (paling tegas), lalu subjek, lalu maksud di dalam rumpunnya."""
    for nama, pola in MAKSUD_UMUM:
        if re.search(pola, q, re.I):
            return nama
    if TENTANG_ALICE.search(q):
        daftar = MAKSUD_ALICE
    elif TENTANG_DIRI.search(q):
        daftar = MAKSUD_USER
    else:
        return "lainnya"
    for nama, pola in daftar:
        if re.search(pola, q, re.I):
            return nama
    return "lainnya"


def main():
    pes = []
    for f in SUMBER:
        if not os.path.exists(f):
            raise SystemExit("tidak ada: %s" % f)
        for ln in open(f, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            m = json.loads(ln)["messages"]
            u = [x["content"] for x in m if x["role"] == "user"]
            a = [x["content"] for x in m if x["role"] == "assistant"]
            if not u or not a:
                continue
            q = " ".join(u[-1].split())
            r = " ".join(a[-1].split())
            if "Latar belakang" in q or "JANGAN dirujuk" in q or BUKAN_NGOBROL.search(q):
                continue
            emo = "netral"
            if r.startswith("["):
                t = r.find("]")
                if t > 0:
                    emo, r = r[1:t], r[t + 1:].strip()
            if q and r:
                pes.append((q, emo, r))

    print("pesan ngobrol (rute spesialis dibuang) : %d" % len(pes))

    bank = collections.defaultdict(list)
    n_domain = 0
    for q, emo, r in pes:
        if JAWABAN_DOMAIN.search(r):
            n_domain += 1
            continue
        bank[klasifikasi(q)].append({"emosi": emo, "kalimat": r})
    print("jawaban dibuang (menyebut domain spesialis) : %d" % n_domain)
    print()

    print("%-18s %6s  %s" % ("maksud", "jumlah", "sebaran emosi"))
    print("-" * 72)
    for nama in URUTAN:
        isi = bank.get(nama, [])
        if not isi:
            continue
        emo = collections.Counter(x["emosi"] for x in isi)
        print("%-18s %6d  %s" % (nama, len(isi),
                                 ", ".join("%s %d" % kv for kv in emo.most_common(4))))
    tot = sum(len(v) for v in bank.values())
    lain = len(bank.get("lainnya", []))
    print("-" * 72)
    print("%-18s %6d  (tak tertangkap: %.0f%%)" % ("TOTAL", tot, 100 * lain / max(1, tot)))

    with open(KELUAR, "w", encoding="utf-8") as f:
        json.dump(dict(bank), f, ensure_ascii=False, indent=1)
    print("\nbank -> %s (%.1f KB)" % (KELUAR, os.path.getsize(KELUAR) / 1024))

    print("\nContoh isi bank (untuk diperiksa kelayakannya):")
    for nama in ("curhat_berat", "curhat_lelah", "tanya_diri", "tanya_perasaan", "pujian"):
        if nama in bank:
            print("\n  [%s]" % nama)
            for x in bank[nama][:3]:
                print("    (%-9s) %s" % (x["emosi"], x["kalimat"][:76]))


if __name__ == "__main__":
    main()
