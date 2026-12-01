"""Korpus GABUNGAN -- semua perilaku AliceBrain sekaligus, dalam satu model.

KENAPA ADA
----------
Sampai sekarang tiap kemampuan diukur di model YANG BERBEDA, dan tiap pelatihan menghapus
kemampuan sebelumnya:

  model_alice2b    -> kepribadian & tag emosi, TAPI tidak bisa meruteka
  model_rute       -> perutean 90%, TAPI kehilangan kepribadian
  model_relevansi2 -> memilih dari konteks 98%, TAPI lupa cara bicara sama sekali
                      (membalas apa pun dengan "X emang bagus.")

Alice yang sesungguhnya butuh SEMUANYA sekaligus di satu model. Itu belum pernah diuji, dan
bukti yang ada justru mengarah ke arah yang mengkhawatirkan -- catastrophic forgetting
terjadi setiap kali.

FORMAT: SATU KELUARAN, TIGA KEPUTUSAN
--------------------------------------
    >> bukain chrome dong
    << [kontrol][excited] Siap, bentar ya!

    >> aku capek banget hari ini
    << [ngobrol][lembut] Istirahat dulu gih, jangan dipaksain.

Tujuan, emosi, lalu ucapan. Untuk kategori spesialis, ucapannya cuma sahutan singkat --
jawaban sebenarnya datang dari Qwen Math / Qwen Code / model pengetahuan, dan AliceBrain
tinggal menyampaikannya nanti lewat slot yang diisi kode (JANGAN pernah membiarkan model
mengetik ulang isi yang sudah kita punya -- SALIN cuma 4-8%).

INI UJI PENENTUAN UKURAN, BUKAN LULUS-GAGAL
--------------------------------------------
User tidak mengunci di 2,9 juta parameter. Mulai dari situ karena paling cepat; kalau ada
perilaku yang runtuh, YANG RUNTUH DULUAN memberi tahu apa yang harus dibesarkan. Ruangnya
lega: d1024 kedalaman 2 (~33 juta) masih ~132 MB untuk inference, sepuluh kali lebih ringan
dari gemma2-2B (~1,5 GB), jadi membesarkan tidak merusak alasan awal memilih model kecil.

CARA PAKAI
----------
    python buat_korpus_alicebrain.py [n_per_kategori]     default 20000
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import buat_korpus_rute as rute          # sumber tunggal bentuk kalimat perutean

ALICE_DIR = "../../Project Alice/dataset/final"
DIALOG = "../data/train_dialog.txt"
KELUAR_TRAIN = "../data/train_alicebrain.txt"
KELUAR_VAL = "../data/val_alicebrain.txt"
BYTE_PER_TOKEN = 3.27
MAKS_TOKEN = 120

# Sahutan singkat per kategori spesialis. Divariasikan supaya model tidak sekadar menghafal
# satu kalimat per kategori -- dan supaya Alice terdengar hidup, bukan seperti mesin tiket.
SAHUTAN = {
    "math": [("netral", "Bentar aku itung."), ("excited", "Ooh gampang, bentar!"),
             ("netral", "Oke, sebentar ya."), ("sarkastik", "Kalkulator rusak ya?"),
             ("netral", "Bentar, aku hitung dulu."), ("excited", "Siap, itung dulu!"),
             ("sarkastik", "Segitu doang sih gampang."), ("netral", "Tunggu sebentar.")],
    "code": [("netral", "Oke, aku cek dulu."), ("excited", "Wih, bentar aku liat!"),
             ("netral", "Bentar aku baca kodenya."), ("sarkastik", "Error lagi? Sini."),
             ("netral", "Sebentar ya, aku periksa."), ("lembut", "Tenang, kita liat bareng."),
             ("excited", "Oke siap, bentar!"), ("netral", "Aku cek sebentar.")],
    "tahu": [("netral", "Bentar aku cari."), ("excited", "Ooh itu, bentar!"),
             ("netral", "Sebentar, aku ingat-ingat."), ("sarkastik", "Ga tau? Ya udah sini."),
             ("netral", "Bentar ya, aku cek."), ("lembut", "Bentar aku cariin."),
             ("excited", "Aku tau nih, bentar!"), ("netral", "Tunggu sebentar ya.")],
    "kontrol": [("excited", "Siap, bentar ya!"), ("netral", "Oke, aku bukain."),
                ("netral", "Sebentar."), ("sarkastik", "Males banget sih, ya udah."),
                ("excited", "Oke siap!"), ("netral", "Bentar aku jalanin."),
                ("lembut", "Iya, bentar ya."), ("netral", "Oke, langsung.")],
}


def pasangan_alice(path):
    """Pasangan (user, [emosi] balasan) dari dataset spesialis, yang muat di seq_len."""
    batas = int(MAKS_TOKEN * BYTE_PER_TOKEN)
    keluar = []
    for ln in open(path, encoding="utf-8"):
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
        if "Latar belakang" in q or "JANGAN dirujuk" in q:
            continue
        if any(t in q or t in r for t in (">>", "<<")):
            continue
        teks = ">> %s\n<< [ngobrol]%s\n\n" % (q, r if r.startswith("[") else "[netral] " + r)
        if len(teks.encode("utf-8")) <= batas:
            keluar.append(teks)
    return keluar


def main():
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 20000
    rnd = random.Random(42)

    train, val = [], []

    # --- kategori spesialis: bentuk kalimat dari buat_korpus_rute, sahutan dari SAHUTAN ---
    print("Kategori spesialis (bentuk kalimat dirakit kombinatorial):")
    for kat, fn in rute.BENTUK.items():
        if kat == "ngobrol":
            continue
        semua = fn()
        rnd.shuffle(semua)
        batas = int(len(semua) * 0.8)
        b_latih, b_uji = semua[:batas], semua[batas:]
        print("  %-8s %5d bentuk -> %4d latih, %4d uji" % (kat, len(semua), len(b_latih), len(b_uji)))
        for sisi, bentuk, jml in ((train, b_latih, n), (val, b_uji, 50)):
            for _ in range(jml):
                s, p, k, a = rnd.choice(bentuk)
                emo, uc = rnd.choice(SAHUTAN[kat])
                sisi.append(">> %s\n<< [%s][%s] %s\n\n"
                            % (rute.isi(kat, s, p, k, a, rnd), kat, emo, uc))

    # --- ngobrol: kepribadian Alice yang sesungguhnya ---
    a_train = pasangan_alice(ALICE_DIR + "/train.jsonl")
    a_val = pasangan_alice(ALICE_DIR + "/val.jsonl")
    print("\nngobrol : %d pasangan Alice latih, %d uji" % (len(a_train), len(a_val)))

    # Subtitle bertag [ngobrol] ikut dicampur: 1.191 pasangan Alice terlalu sedikit untuk
    # mengimbangi 80.000 contoh spesialis, dan mengulangnya puluhan kali mengundang hafalan.
    sub = []
    with open(DIALOG, encoding="utf-8") as f:
        blok = []
        for baris in f:
            if baris.strip():
                blok.append(baris)
            elif blok:
                t = "".join(blok)
                sub.append(t.replace("<< ", "<< [ngobrol][netral] ", 1) + "\n")
                blok = []
                if len(sub) >= n // 2:
                    break
    ulang = max(1, (n - len(sub)) // max(1, len(a_train)))
    train += a_train * ulang + sub
    val += a_val[:50]
    print("          %d Alice (x%d) + %d subtitle bertag [ngobrol]"
          % (len(a_train) * ulang, ulang, len(sub)))

    rnd.shuffle(train)
    rnd.shuffle(val)
    with open(KELUAR_TRAIN, "w", encoding="utf-8") as f:
        f.writelines(train)
    with open(KELUAR_VAL, "w", encoding="utf-8") as f:
        f.writelines(val)

    bt, bv = os.path.getsize(KELUAR_TRAIN), os.path.getsize(KELUAR_VAL)
    print()
    print("Train : %.2f MB, %d contoh -> %s" % (bt / 1048576, len(train), KELUAR_TRAIN))
    print("Val   : %.2f MB, %d contoh -> %s" % (bv / 1048576, len(val), KELUAR_VAL))
    print("Token : ~%.2f juta latih" % (bt / BYTE_PER_TOKEN / 1e6))
    print()
    print("Contoh:")
    for t in train[:5]:
        print("  " + t.rstrip().replace("\n", "  |  ")[:110])


if __name__ == "__main__":
    main()
