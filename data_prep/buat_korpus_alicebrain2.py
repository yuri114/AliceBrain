"""Korpus AliceBrain v2 -- jalur ngobrol diubah dari MENGARANG jadi MEMILIH.

KENAPA ADA
----------
Uji gabungan (3 Sep 2026) berhasil di 2,9 juta parameter: rute 99%, format 99%, emosi 99%,
tanpa satu pun perilaku runtuh. Tapi pemisahannya sangat bersih:

  Sahutan spesialis (dipilih dari 8 kalimat tetap) : SEMPURNA
      "bukain discord dong" -> "[kontrol][excited] Siap, bentar ya!"
  Ucapan ngobrol (dikarang dari nol)               : MASIH RUSAK
      "aku capek banget hari ini" -> "[ngobrol][lembut] Progress kamu seneng sih, kamu"
      (tag [lembut] TEPAT, rute benar, kalimatnya tidak nyambung)

Polanya konsisten sepanjang proyek: MEMILIH kuat (PILIH 92-98%), MENGARANG lemah
(SALIN 4-8%, ucapan bebas selalu rusak). Jadi jalur terakhir yang tersisa diubah bentuknya
agar memakai kemampuan yang ADA, bukan yang tidak ada.

BENTUK BARU
-----------
    >> aku capek banget hari ini
    - Wih seru banget!
    - Istirahat dulu gih, jangan dipaksain.
    - Hah? Serius?
    << [ngobrol][lembut] 2

Kandidat disodorkan di prompt; model cukup menunjuk nomornya. Di produksi kandidat datang
dari pencarian di bank kalimat Alice -- komponen RAG biasa. Kepribadiannya dijamin karena
kalimatnya memang tulisan Alice, bukan karangan model.

Kategori spesialis TIDAK diberi kandidat: sahutannya sudah sempurna apa adanya, dan model
belajar membedakan "ada kandidat -> pilih" dari "tidak ada -> rute + sahutan".

DISIPLIN
--------
Pengecoh diambil ACAK dari bank, berganti tiap contoh, jadi model tidak bisa menghafal
"jawaban selalu nomor sekian". Pasangan validasi (136 pasangan Alice yang ditahan) tidak
pernah dilatih, dan pengecohnya pun diacak ulang.

CARA PAKAI
----------
    python buat_korpus_alicebrain2.py [n_per_kategori] [n_kandidat]   default 20000 3
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import buat_korpus_rute as rute
import buat_korpus_alicebrain as gabung

KELUAR_TRAIN = "../data/train_alicebrain2.txt"
KELUAR_VAL = "../data/val_alicebrain2.txt"
BYTE_PER_TOKEN = 3.27
MAKS_BYTE = int(120 * BYTE_PER_TOKEN)


def pasangan(path):
    """(pertanyaan, emosi, balasan) dari dataset Alice -- balasan dipakai sebagai bank."""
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
        if any(t in q or t in r for t in (">>", "<<", "\n-")):
            continue
        emo = "netral"
        if r.startswith("["):
            tutup = r.find("]")
            if tutup > 0:
                emo, r = r[1:tutup], r[tutup + 1:].strip()
        # Kandidat harus PENDEK: tiga kandidat + pertanyaan harus muat di seq_len 128.
        if 8 <= len(r) <= 90 and q:
            keluar.append((q, emo, r))
    return keluar


def main():
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 20000
    k = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
    rnd = random.Random(42)

    a_train = pasangan(gabung.ALICE_DIR + "/train.jsonl")
    a_val = pasangan(gabung.ALICE_DIR + "/val.jsonl")
    bank_train = [r for _, _, r in a_train]
    bank_val = [r for _, _, r in a_val] + bank_train
    print("Pasangan Alice: %d latih, %d uji (balasan <= 90 karakter agar muat %d kandidat)"
          % (len(a_train), len(a_val), k))

    def blok_ngobrol(item, bank, rnd):
        q, emo, benar = item
        pengecoh = [x for x in rnd.sample(bank, k + 3) if x != benar][:k - 1]
        kandidat = pengecoh + [benar]
        rnd.shuffle(kandidat)
        idx = kandidat.index(benar) + 1
        baris = "\n".join("- " + c for c in kandidat)
        return ">> %s\n%s\n<< [ngobrol][%s] %d\n\n" % (q, baris, emo, idx)

    train, val = [], []

    # --- kategori spesialis: tanpa kandidat, sahutan tetap (sudah sempurna) ---
    print("\nKategori spesialis (tanpa kandidat):")
    for kat, fn in rute.BENTUK.items():
        if kat == "ngobrol":
            continue
        semua = fn()
        rnd.shuffle(semua)
        batas = int(len(semua) * 0.8)
        for sisi, bentuk, jml in ((train, semua[:batas], n), (val, semua[batas:], 50)):
            for _ in range(jml):
                s, p, kk, a = rnd.choice(bentuk)
                emo, uc = rnd.choice(gabung.SAHUTAN[kat])
                sisi.append(">> %s\n<< [%s][%s] %s\n\n"
                            % (rute.isi(kat, s, p, kk, a, rnd), kat, emo, uc))
        print("  %-8s %5d bentuk" % (kat, len(semua)))

    # --- ngobrol: dengan kandidat, model memilih ---
    for _ in range(n):
        t = blok_ngobrol(rnd.choice(a_train), bank_train, rnd)
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            train.append(t)
    for it in a_val:
        t = blok_ngobrol(it, bank_val, rnd)
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            val.append(t)
    print("\nngobrol : %d contoh latih (kandidat diacak ulang tiap contoh), %d uji"
          % (n, len(a_val)))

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
    print("Token : ~%.2f juta latih  (acak murni untuk ngobrol = %.0f%%)"
          % (bt / BYTE_PER_TOKEN / 1e6, 100.0 / k))
    print()
    print("Contoh ngobrol:")
    for t in train:
        if "[ngobrol]" in t:
            print("  " + t.rstrip().replace("\n", "\n  "))
            break


if __name__ == "__main__":
    main()
