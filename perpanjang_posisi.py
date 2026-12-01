"""PERPANJANG KONTEKS CHECKPOINT (C0, 17 Nov 2026): seq_len 64 -> T_baru, tanpa mengubah bobot lain.

Format checkpoint (engine/model.hpp simpan_model): ModelConfig 6 x int32 {vocab, n_layer, d_model, n_head, d_ff, seq_len}, lalu
parameter double berurutan menurut daftar_parameter(): emb_karakter (vocab x d), emb_posisi (seq_len x d), sisanya. Hanya
emb_posisi yang bergantung pada seq_len (mask causal dibuat ulang saat muat), jadi cukup menyisipkan baris posisi baru.
Isi baris baru:
  salin  : baris p diisi baris (p mod 64) -- cara Longformer (salin embedding posisi lama berulang), lalu pretraining lanjutan.
  acak   : uniform +/-0,1 (= init bawaan engine), seed tetap.
Posisi 0..63 identik persis -> keluaran model untuk urutan <= 64 token tidak berubah (diuji dgn skor_sft di jalur produksi).
Pakai: python perpanjang_posisi.py <masuk.bin> <keluar.bin> <T_baru> [salin|acak]
"""
import random
import struct
import sys


def main():
    src, dst, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
    cara = sys.argv[4] if len(sys.argv) > 4 else "salin"
    b = open(src, "rb").read()
    vocab, n_layer, d, n_head, d_ff, T0 = struct.unpack("<6i", b[:24])
    assert T > T0, (T, T0)
    o_pos = 24 + 8 * vocab * d
    o_akhir = o_pos + 8 * T0 * d
    pos = list(struct.unpack("<%dd" % (T0 * d), b[o_pos:o_akhir]))
    rng = random.Random(4242)
    baru = []
    for p in range(T0, T):
        if cara == "salin":
            baru += pos[(p % T0) * d:(p % T0 + 1) * d]
        elif cara == "acak":
            baru += [rng.uniform(-0.1, 0.1) for _ in range(d)]
        else:
            raise SystemExit("cara tak dikenal: " + cara)
    hdr = struct.pack("<6i", vocab, n_layer, d, n_head, d_ff, T)
    with open(dst, "wb") as f:
        f.write(hdr + b[24:o_akhir] + struct.pack("<%dd" % len(baru), *baru) + b[o_akhir:])
    print("%s: vocab %d, %d lapis, d %d, %d head, d_ff %d | seq_len %d -> %d (%s) -> %s" % (
        src, vocab, n_layer, d, n_head, d_ff, T0, T, cara, dst))


if __name__ == "__main__":
    main()
