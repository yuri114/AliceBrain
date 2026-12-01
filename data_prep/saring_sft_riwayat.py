# Saring pasangan SFT yang balasannya bergantung pada riwayat yang TIDAK terlihat model (14 Okt 2026).
#
# Latar: SFT hanya memberi model SATU pesan terakhir, padahal balasan aslinya ditulis dengan tahu seluruh percakapan.
# Audit 14 Okt (351 rb pasangan bergiliran >=2): kata isi balasan nyambung ke PESAN 33,4%, nyambung HANYA ke giliran
# sebelumnya 29,5%, tanpa kata bersama 37,1%. Yang 29,5% itu mengajari "balasan boleh membawa hal yang tak ada di pesan".
#
# Aturan (kasar, berbasis kata): buang pasangan i bila kata isi balasan beririsan dengan riwayat (pesan-pesan sebelum
# pesan i dalam percakapan yang sama) TAPI tidak beririsan dengan pesan i. Sisanya (termasuk "tanpa kata bersama" dan
# giliran pertama) dipertahankan.
# REVISI setelah cek acak 10 pasangan buangan: kata umum ("dulu", "pasti", "banyak", "susah") bikin ~separuh buangan
# sebenarnya balasan wajar. Kini irisan-dengan-riwayat hanya menghitung kata JARANG (muncul di < AMBANG_DF baris pesan,
# dihitung dari berkas masuk itu sendiri; contoh: "essay", "blog", "coding", "aplikasi" lolos, "warung"/"susah" tidak).
# Percakapan direkonstruksi dari urutan baris: baris i-1 bagian dari percakapan yang sama bila balasan baris i-1 ==
# pesan baris i (buat_pasangan_sft.py menulis berurutan).
#
# Pakai: python saring_sft_riwayat.py <masuk.tsv> <keluar.tsv>
import re
import sys

STOP = set(
    "yang dan di ke dari itu ini aku kamu saya anda ya sih nggak gak juga aja kok dong deh tapi kan lagi udah sudah ada "
    "apa iya buat untuk bisa jadi kalau kayak banget nih tuh mau sama dengan atau karena lebih masih belum emang memang "
    "tidak akan oh wah gitu kalo harus terus pernah biar jangan coba makin baru cuma bener betul".split()
)


AMBANG_DF = 0.005  # 0,5% baris


def kata_isi(t):
    return set(w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 3)


def main():
    masuk, keluar = sys.argv[1], sys.argv[2]
    df = {}
    n_baris = 0
    with open(masuk, encoding="utf-8") as f:
        for ln in f:
            n_baris += 1
            for w in set(re.findall(r"[a-z]+", ln.split("\t")[0].lower())):
                df[w] = df.get(w, 0) + 1
    batas = AMBANG_DF * n_baris
    jarang = lambda ws: set(w for w in ws if df.get(w, 0) < batas)
    n = simpan = buang = 0
    sebelum = None  # (pesan, balasan) baris sebelumnya
    riwayat = set()  # kata isi semua pesan sebelum pesan sekarang dalam percakapan yang sama
    with open(masuk, encoding="utf-8") as f, open(keluar, "w", encoding="utf-8", newline="\n") as g:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            m, r = p[0], p[1]
            if sebelum is not None and sebelum[1] == m:
                riwayat |= kata_isi(sebelum[0])
            else:
                riwayat = set()
            sebelum = (m, r)
            n += 1
            R, M = kata_isi(r), kata_isi(m)
            if riwayat and not (R & M) and jarang(R & (riwayat - M)):
                buang += 1
                continue
            g.write(ln if ln.endswith("\n") else ln + "\n")
            simpan += 1
    print(f"{masuk}: {n} pasangan, disimpan {simpan} ({100 * simpan / n:.1f}%), dibuang {buang} ({100 * buang / n:.1f}%)")


if __name__ == "__main__":
    main()
