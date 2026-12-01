"""Rapikan berkas fakta 21-33 (13 Nov 2026): buang pertanyaan yang tidak dijawab kalimat jawabannya (tinjauan tangan saat
menulis, aturan sama dgn rapikan_fakta_claude.py). Gagal bila ada pertanyaan tak ditemukan atau fakta tersisa < 3 pertanyaan.
Pakai: python data_prep/rapikan_fakta_claude_2.py
"""
import glob
import io
import os
import sys

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "fakta_claude")
BUANG = [
 # 21
 "Kenapa leher juga bisa dipakai meraba nadi?", "Tinggi badan bisa turun berapa?", "Kenapa huruf r butuh lidah bergetar?",
 "Keriput bisa dicegah?", "Kenapa perlu suntik tetanus?",
 # 22
 "Hewan khas Sulawesi apa saja?", "Kok kasuari tidak bisa terbang?", "Burung apa yang umurnya paling panjang?",
 "Ada ikan yang bisa hidup di dua jenis air?", "Harimau apa yang masih ada di Indonesia?", "Kok harimau jawa bisa punah?",
 "Kenapa kaki gajah besar seperti tiang?", "Kenapa lalat bertelur di sampah?", "Jerapah tidur berdiri ya?",
 "Kok gurita punya tiga jantung?",
 # 23
 "Apa bedanya cendol dan dawet?", "Kenapa puncak tumpeng dipotong orang penting?", "Kok lemang wangi bambu?",
 "Kenapa susu kedelai harus direbus?", "Kenapa minyak goreng biasa tidak membeku?", "Kenapa susu bubuk tahan lama?",
 "Kenapa namanya kopi joss?", "Kok kerak telor dimasak tanpa minyak?", "Kenapa dodol kenyal dan lengket?",
 "Kok sate lilit pakai daging cincang?", "Kok ayam betutu dibungkus daun?",
 # 24
 "Kok tinta pulpen tidak tumpah?", "Kenapa pulpen disebut ballpoint?", "Kenapa resleting rusak kalau giginya bengkok?",
 "Kok velcro berbunyi saat dibuka?", "Apa bedanya sampo dan kondisioner?", "Kenapa blender berisik?",
 "Gelas kertas bisa didaur ulang biasa?", "Kenapa cahaya merusak obat?", "Kok flashdisk kecil bisa menyimpan banyak file?",
 "Kok mouse tidak jalan di permukaan kaca?", "Kapan pakai sekrup dan kapan paku?", "Kok septic tank harus disedot berkala?",
 "Kenapa sampah terbuka bau?",
 # 25
 "Kenapa embun upas merusak tanaman kentang?", "Kok kristal salju bersegi enam?", "Seberapa cepat gletser bergerak?",
 "Gletser ada di mana saja?", "Batu apung dipakai untuk apa?", "Kenapa layangan lebih stabil di ketinggian?",
 "Kenapa harus waspada gempa susulan?", "Kenapa banyak orang terseret ombak di pantai selatan?",
 "Kok gunung es berbahaya untuk kapal?", "Kenapa gunung api punya kawah di puncak?",
 # 26
 "Kenapa email spam banyak sekali?", "Kenapa koneksi pakai VPN kadang lebih lambat?", "Kenapa emoji baru tidak muncul di HP lama?",
 "Kok kuota 1 GB cepat habis?", "Drone dikendalikan pakai apa?", "Bahaya deepfake apa?", "Kenapa hasil selfie beda dengan pratinjau?",
 # 27
 "Kenapa sepak bola sebelas lawan sebelas?", "Kenapa ring basket setinggi itu?", "Kok pemain basket harus tinggi?",
 "Kenapa voli maksimal tiga sentuhan?", "Kok pelari maraton tidak start jongkok?", "Kok pemain takraw bisa menendang tinggi?",
 "Kenapa karapan sapi memakai sepasang sapi?", "Kok tuts hitam lebih sedikit?", "Kenapa biola tidak dipetik?",
 "Kenapa Raden Saleh disebut pelukis modern pertama Indonesia?", "Kok penari Saman bisa sangat kompak?",
 "Kenapa pantun punya sampiran?", "Kenapa medali emas tidak emas semua?",
 # 28
 "Kata persen berasal dari mana?", "Kenapa angka Romawi pakai huruf?", "Kenapa Amerika pakai Fahrenheit?",
 "Kok cahaya lebih cepat dari apa pun?", "Siapa yang menyusun unsur jadi tabel?", "Kenapa susah berjalan di es licin?",
 "Kenapa sudut segitiga totalnya 180 derajat?", "Kenapa suara keras merusak telinga kalau lama?",
 "Apa bedanya bunga tunggal dan majemuk?", "Kenapa ukuran TV pakai inci?", "Kok timbangan mengukur berat bukan massa?",
 # 29
 "Kenapa Habibie disebut Bapak Teknologi?", "Megawati anak siapa?", "Kok Soeharto bisa memimpin lama sekali?",
 "Orde Baru berakhir kapan?", "Kenapa Belanda datang ke Banten?", "Kok Jepang bisa menguasai Indonesia?",
 "Tut Wuri Handayani bahasa apa?", "Kok PON pertama di Solo?", "Kenapa Gelora Bung Karno dibangun?",
 "Organisasi pergerakan nasional pertama apa?",
 # 30
 "Gimana cara mengurangi jejak karbon?", "Kenapa Indonesia belum pakai listrik nuklir?", "Reaktor riset itu untuk apa?",
 "Kenapa kita perlu hemat air?", "Kok sampah plastik harus kering untuk ecobrick?", "Kenapa trenggiling banyak ditangkap?",
 "Kenapa sampah harus dipilah dulu untuk bank sampah?", "Kok minyak sawit bisa jadi bahan bakar?",
 # 31
 "Kenapa bayi sering diolesi minyak kayu putih?", "Kok masuk angin hanya dikenal di Indonesia?",
 "Kenapa arisan jadi ajang kumpul-kumpul?", "Kok halalbihalal jadi tradisi di kantor?", "Kapan biasanya ada lomba panjat pinang?",
 "Harga di pasar tradisional ditentukan gimana?", "BPN itu lembaga apa?", "Kenapa pekerja perlu NPWP?",
 "NPWP dipakai untuk urusan apa?",
 # 32
 "Minuman yang aman untuk kucing apa?", "Kenapa menjemur burung tidak siang terik?", "Berapa sering anjing perlu jalan?",
 "Kucing betina atau jantan yang disteril?",
 # 33
 "Kok mesin MRI berisik dan besar?", "Kok gips harus dipakai berminggu-minggu?", "Jarum suntik bekas dibuang ke mana?",
 "Boleh nggak kapsul dibuka isinya?", "Kapsul obat terbuat dari apa?", "Semua tablet boleh dibelah?",
 "Berapa lama puasa sebelum operasi?",
]


def main():
    sisa = set(BUANG)
    if len(sisa) != len(BUANG):
        sys.exit("ada pertanyaan ganda di daftar")
    berkas = [f for f in sorted(glob.glob(os.path.join(DIR, "fakta_*.tsv"))) if "21" <= os.path.basename(f)[6:8] <= "33"]
    hasil = {}
    for f in berkas:
        out = []
        for b in io.open(f, encoding="utf-8"):
            if not b.strip():
                continue
            k, j, t = b.rstrip("\n").split("\t")
            qs = []
            for q in t.split("|"):
                if q in sisa:
                    sisa.discard(q)
                else:
                    qs.append(q)
            if len(qs) < 3:
                sys.exit("[%s] tinggal %d pertanyaan" % (k, len(qs)))
            out.append("\t".join([k, j, "|".join(qs)]))
        hasil[f] = out
    if sisa:
        sys.exit("TIDAK DITEMUKAN: %s" % sorted(sisa))
    for f, out in hasil.items():
        with io.open(f, "w", encoding="utf-8", newline="\n") as o:
            o.write("\n".join(out) + "\n")
    print("dibuang %d pertanyaan dari %d berkas" % (len(BUANG), len(hasil)))


if __name__ == "__main__":
    main()
