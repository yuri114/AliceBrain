"""Membersihkan keluaran generasi -- MEMPERBAIKI dulu, membuang hanya kalau tak terpulihkan.

KENAPA ADA
----------
Audit buta atas batch generasi menemukan ~17,5% pasangan tidak benar-benar menanggapi.
Angka itu SAMA dengan XPersona (82,5% lawan 82,5%, p=1,000) -- korpus yang sudah kita
pakai melatih. Jadi derau semantik itu tidak membuat korpus baru lebih buruk dari yang ada.

Yang PENTING: derau semantik TIDAK BISA disaring. Lima alat proksi sudah gagal
(MiniLM, hakim YA/TIDAK, likelihood x2 dengan AUC 0,673 lawan kunci emas manusia, dan
SEMUA penanda sintaktis dengan AUC ~0,50). Alat likelihood butuh ~9 detik per pasangan;
untuk 116.000 pasangan itu 290 jam. Tidak ada jalan ke sana.

Yang BISA dikerjakan cuma cacat PERMUKAAN, dan hasil pengukurannya mengejutkan:

    mulai dengan '...'        304  (5,9%)   <- artefak gaya model persona
    jawaban < 3 kata           49  (0,9%)
    tanpa huruf sama sekali    31  (0,6%)
    kata diulang beruntun      31  (0,6%)
    diakhiri koma               5  (0,1%)

Yang terbesar (`...`) TERNYATA BUKAN KERUSAKAN. Isinya sehat, cuma diawali tiga titik:

    "... Coba minum air putih dulu, jangan langsung minum kopi atau jus."
    "... Masih ada waktu, coba cari penambahan kereta."

Membuangnya berarti menghapus 304 pasangan bagus karena tanda baca. Maka berkas ini
MEMPERBAIKI lebih dulu dan hanya membuang yang benar-benar tidak bisa dipulihkan --
membalik urutan yang biasanya diambil ("saring dulu, tanya belakangan").

Pakai: python bersihkan_generasi.py <masuk.txt> [keluar.txt]
"""
import io
import re
import sys

AWALAN_BUANG = re.compile(r"^[\.…\s\-]+")      # "...", "…", "- ", spasi berlebih
ULANG = re.compile(r"\b(\w+)(\s+\1\b)+", re.IGNORECASE)

# TAG PERSONA yang BOCOR dari model. `alice-v2026.08.gguf` di-fine-tune dengan penanda
# nada di depan balasan ([sarkastik], [netral], [lembut], [panik], ...) dan sebagian lolos
# ke keluaran. Ditemukan 19 Sep 2026 saat penilaian buta -- dua dari 80 pasangan membawanya.
# Dihitung sesudahnya, dan jumlahnya NAIK seiring prompt makin situasional:
#
#     batch 1 (topik saja)    1,27%   -- [sarkastik] 49, [netral] 13
#     batch 2 (topik saja)    2,18%
#     batch 3 (topik x sudut) 4,06%   -- [sarkastik] 156, [netral] 82, [lembut] 19
#
# Prompt yang meminta situasi emosional ("seseorang mengeluh", "seseorang khawatir")
# tampaknya memanggil mode persona model. Tagnya DIBUANG, bukan pasangannya -- isi
# setelah tag biasanya utuh, sama seperti kasus "...".
TAG_PERSONA = re.compile(r"\[[a-zA-Z_]+\]")


def baca(path):
    pisah = chr(10) + chr(10)
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split(pisah):
        x = [t for t in b.strip().split(chr(10)) if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def perbaiki(teks):
    """Buang awalan artefak, rapikan spasi, buang koma menggantung, redam kata berulang."""
    t = TAG_PERSONA.sub(" ", teks)
    t = AWALAN_BUANG.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(",;: ").strip()
    # "doang doang" -> "doang". Pengulangan beruntun selalu artefak, bukan gaya.
    t = ULANG.sub(lambda m: m.group(1), t)
    return t


def layak(q, a):
    """Syarat minimum SESUDAH diperbaiki. Longgar sengaja -- ini data latih, bukan ujian."""
    if not re.search(r"[a-zA-Z]", q) or not re.search(r"[a-zA-Z]", a):
        return False
    if len(a.split()) < 3 or len(q.split()) < 2:
        return False
    if len(a) > 200 or len(q) > 200:
        return False
    if a.lower().strip("?.! ") == q.lower().strip("?.! "):
        return False
    return True


def main():
    if len(sys.argv) < 2:
        print("Pakai: python bersihkan_generasi.py <masuk.txt> [keluar.txt]")
        return
    masuk = sys.argv[1]
    keluar = sys.argv[2] if len(sys.argv) > 2 else masuk.replace(".txt", "_bersih.txt")

    ps = baca(masuk)
    diperbaiki = 0
    dibuang = 0
    lihat = set()
    out = []
    for q, a in ps:
        q2, a2 = perbaiki(q), perbaiki(a)
        if (q2, a2) != (q, a):
            diperbaiki += 1
        if not layak(q2, a2):
            dibuang += 1
            continue
        if (q2, a2) in lihat:
            dibuang += 1
            continue
        lihat.add((q2, a2))
        out.append((q2, a2))

    with io.open(keluar, "w", encoding="utf-8") as f:
        for q, a in out:
            f.write(">> " + q + chr(10) + "<< " + a + chr(10) + chr(10))

    print("%s -> %s" % (masuk, keluar))
    print("  masuk     : %d pasangan" % len(ps))
    print("  DIPERBAIKI: %d (%.1f%%)  <- dipulihkan, bukan dibuang"
          % (diperbaiki, 100.0 * diperbaiki / max(1, len(ps))))
    print("  dibuang   : %d (%.1f%%)" % (dibuang, 100.0 * dibuang / max(1, len(ps))))
    print("  keluar    : %d pasangan" % len(out))


if __name__ == "__main__":
    main()
