"""Mengubah dataset spesialis Alice (JSONL messages) jadi korpus dialog AliceBrain -- tahap 2b.

KENAPA ADA
----------
Tahap 2a (400rb pasangan subtitle) berhasil mengajari STRUKTUR: model menghasilkan tepat
satu giliran jawaban lalu berhenti. Tapi isinya tetap tidak menjawab -- dan itu wajar,
karena data latihnya sendiri sering tidak menjawab. Dialog film penuh pertanyaan yang
dibalas pertanyaan lain ("Archer, apa kau baik-baik saja?" -> "Siapa disana?").

Dataset spesialis Alice berbeda: setiap pasangan adalah tanya-jawab SUNGGUHAN di mana
jawabannya memang menanggapi pertanyaannya. Itu sinyal yang tidak ada di subtitle.

Jumlahnya cuma ~1.230 pasangan yang muat di seq_len 128 -- sangat sedikit. Karena itu
data subtitle tahap 2a IKUT DICAMPUR: tanpa itu, model dilatih ribuan langkah pada 1.230
contoh yang sama dan akan menghafal alih-alih belajar, sekaligus melupakan struktur yang
baru saja dikuasai.

FORMAT
------
Sama persis dengan tahap 2a supaya model tidak perlu belajar penanda baru:
    >> pesan user
    << balasan Alice

CARA PAKAI
----------
    python buat_korpus_alice.py [ulang] [n_subtitle]      default 15 30000
"""
import json
import os
import random
import sys

SUMBER_DIR = "../../Project Alice/dataset/final"
DIALOG = "../data/train_dialog.txt"
KELUAR_TRAIN = "../data/train_alice.txt"
KELUAR_VAL = "../data/val_alice.txt"
BYTE_PER_TOKEN = 3.27
MAKS_TOKEN = 120


def ambil_pasangan(path: str):
    """(user terakhir, assistant terakhir) dari tiap baris JSONL, yang muat di seq_len."""
    batas = int(MAKS_TOKEN * BYTE_PER_TOKEN)
    keluar = []
    n_total = n_panjang = n_penanda = n_preamble = 0
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            n_total += 1
            m = json.loads(ln)["messages"]
            u = [x["content"] for x in m if x["role"] == "user"]
            a = [x["content"] for x in m if x["role"] == "assistant"]
            if not u or not a:
                continue
            q = " ".join(u[-1].split())
            r = " ".join(a[-1].split())
            # 4% contoh menaruh instruksi sistem di sisi user ("Latar belakang dari
            # obrolan/ingatan sebelumnya..."). Itu bukan pesan user, dan AliceBrain tidak
            # akan pernah menerimanya -- melatihnya cuma mengajari model menunggu preamble
            # yang tak pernah datang.
            if "Latar belakang" in q or "JANGAN dirujuk" in q:
                n_preamble += 1
                continue
            # Penanda tidak boleh muncul di isi -- kalau ada, batas gilirannya jadi ambigu
            # dan model bisa belajar mengakhiri giliran di tengah kalimat.
            if ">>" in q or "<<" in q or ">>" in r or "<<" in r:
                n_penanda += 1
                continue
            teks = ">> " + q + "\n<< " + r + "\n\n"
            if len(teks.encode("utf-8")) > batas:
                n_panjang += 1
                continue
            keluar.append(teks)
    print("  %s: %d baris -> %d dipakai (%d terlalu panjang, %d memuat penanda, "
          "%d preamble instruksi)"
          % (os.path.basename(path), n_total, len(keluar), n_panjang, n_penanda, n_preamble))
    return keluar


def main():
    ulang = int(sys.argv[1]) if len(sys.argv) >= 2 else 15
    n_sub = int(sys.argv[2]) if len(sys.argv) >= 3 else 30000

    p_train = SUMBER_DIR + "/train.jsonl"
    p_val = SUMBER_DIR + "/val.jsonl"
    for p in (p_train, p_val, DIALOG):
        if not os.path.exists(p):
            raise SystemExit("tidak ada: %s" % p)

    print("Ekstraksi pasangan Alice:")
    alice_train = ambil_pasangan(p_train)
    alice_val = ambil_pasangan(p_val)
    print()

    # Campuran subtitle: menjaga struktur giliran tetap hidup dan meredam hafalan.
    print("Campuran subtitle dari %s:" % os.path.basename(DIALOG))
    sub = []
    with open(DIALOG, encoding="utf-8") as f:
        blok = []
        for baris in f:
            if baris.strip():
                blok.append(baris)
            elif blok:
                sub.append("".join(blok) + "\n")
                blok = []
                if len(sub) >= n_sub:
                    break
    print("  %d pasangan subtitle diambil" % len(sub))
    print()

    campur = alice_train * ulang + sub
    random.seed(42)
    random.shuffle(campur)

    with open(KELUAR_TRAIN, "w", encoding="utf-8") as f:
        f.writelines(campur)
    with open(KELUAR_VAL, "w", encoding="utf-8") as f:
        f.writelines(alice_val)

    bt = os.path.getsize(KELUAR_TRAIN)
    bv = os.path.getsize(KELUAR_VAL)
    n_alice = len(alice_train) * ulang
    print("Train : %.2f MB, %d pasangan -> %s" % (bt / 1048576, len(campur), KELUAR_TRAIN))
    print("        %d Alice (%d unik x %d) + %d subtitle -- Alice %.0f%% dari data"
          % (n_alice, len(alice_train), ulang, len(sub), 100 * n_alice / len(campur)))
    print("Val   : %.2f MB, %d pasangan Alice MURNI -> %s"
          % (bv / 1048576, len(alice_val), KELUAR_VAL))
    print("        (validasi sengaja tanpa subtitle: yang diukur kemampuan menjawab "
          "ala Alice, bukan meniru dialog film)")
    print()
    print("Token : ~%.2f juta latih, ~%.0f ribu validasi"
          % (bt / BYTE_PER_TOKEN / 1e6, bv / BYTE_PER_TOKEN / 1e3))
    print()
    print("Contoh 2 pasangan Alice:")
    for t in alice_train[:2]:
        for b in t.rstrip().split("\n"):
            print("  " + b[:150])
        print()


if __name__ == "__main__":
    main()
