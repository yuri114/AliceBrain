"""BM25 pesan -> fakta dgn indeks terbalik (17 Nov 2026, C: fakta di konteks). Rumus & dokumen IDENTIK uji_pencari_fakta.py
(diag_ambil_fakta.bm25_peringkat: k1 1,2, b 0,75, idf log(1 + (N-n+0,5)/(n+0,5)), kata = [a-z0-9]+ huruf kecil), hanya lebih
cepat (cuma dokumen yang berbagi kata). Dokumen per fakta = pertanyaan LATIH fakta itu + kalimat jawaban.
GERBANG: fakta teratas dipakai hanya bila skornya >= AMBANG (A2b, uji_gerbang_kalibrasi.py: Youden J DEV pos lawan DEV
dgn fakta sendiri dibuang; v10 pertahankan 88% / tolak 92%).
"""
import collections
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buat_sft_diag_dosis import pasangan_latih

AMBANG = 15.123


def kata(t):
    return re.findall(r"[a-z0-9]+", t.lower())


class Bm25Fakta:
    def __init__(self, k1=1.2, b=0.75):
        fakta, latih, dev = pasangan_latih()
        self.fakta, self.dev = fakta, dev
        self.jawab = [f["jawab"].strip() for f in fakta]
        q = collections.defaultdict(list)
        for i, t, _ in latih:
            q[i].append(t)
        dok = [" ".join(q[i]) + " " + self.jawab[i] for i in range(len(fakta))]
        tf = [collections.Counter(kata(d)) for d in dok]
        pj = [sum(t.values()) for t in tf]
        rata = sum(pj) / len(dok)
        df = collections.Counter(w for t in tf for w in t)
        N = len(dok)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.post = collections.defaultdict(list)
        for j, (t, L) in enumerate(zip(tf, pj)):
            for w, c in t.items():
                self.post[w].append((j, self.idf[w] * c * (k1 + 1) / (c + k1 * (1 - b + b * L / rata))))

    def skor(self, q):
        s = collections.defaultdict(float)
        for w in set(kata(q)):
            for j, v in self.post.get(w, ()):
                s[j] += v
        return s

    def teratas(self, q):
        """(indeks fakta, skor) teratas; (None, 0.0) bila tak ada kata yang sama. Seri -> indeks terkecil."""
        s = self.skor(q)
        if not s:
            return None, 0.0
        j = min(s, key=lambda k: (-s[k], k))
        return j, s[j]

    def konteks(self, q):
        """Teks fakta untuk konteks (gerbang AMBANG) atau '' -> (teks, indeks atau None)."""
        j, v = self.teratas(q)
        return (self.jawab[j], j) if (j is not None and v >= AMBANG) else ("", None)
