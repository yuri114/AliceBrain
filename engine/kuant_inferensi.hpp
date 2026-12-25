// Q2b (25 Des 2026): bobot TERKUANTISASI di memori saat inferensi (CPU). Berkas ALQUANT1 (kuantisasi_simpan.py) dibaca TANPA
// didekuantisasi: tiap matriks disimpan sbg kode k-bit (8 = 1 byte, 4 = dua per byte) + skala/min float per kelompok.
// Nilai dihitung saat dipakai: simetris (q - qm) * s, asimetris lo + q * s -- operasi double yang SAMA dgn muat_model_alq
// (half -> float -> double eksak), jadi hasil inferensi IDENTIK BIT dgn model yang didekuantisasi penuh.
// Kanal = baris keluaran ALQ: kolom keluaran utk W_* (sumbu masukan 0), baris (token/posisi) utk emb & pos (sumbu 1).
#pragma once
#include "model.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

struct QSub {
    int k = 0;              // 0 = float biasa (tensor f16 di berkas), selain itu bit per kode
    bool asim = false;
    int g = 0, ng = 0, n_in = 0, n_out = 0;
    long long qm = 0;
    std::vector<uint8_t> kode;  // aliran bit LSB-dulu, kanal-mayor (n_out x n_in)
    std::vector<float> s, lo, f;
    inline long long kode_ke(size_t e) const {
        if (k == 8) return kode[e];
        if (k == 4) return (kode[e >> 1] >> ((e & 1) * 4)) & 15;
        long long q = 0;
        for (int t = 0; t < k; ++t) { const size_t p = e * k + t; q |= (long long)((kode[p >> 3] >> (p & 7)) & 1) << t; }
        return q;
    }
    inline double nilai(int o, int c) const {
        if (k == 0) return static_cast<double>(f[(size_t)o * n_in + c]);
        const size_t e = (size_t)o * n_in + c, gi = (size_t)o * ng + c / g;
        const long long q = kode_ke(e);
        return asim ? static_cast<double>(lo[gi]) + static_cast<double>(q) * static_cast<double>(s[gi])
                    : static_cast<double>(q - qm) * static_cast<double>(s[gi]);
    }
    // sum_c x[c] * nilai(o, c), c naik (urutan = kali_vm double)
    inline double titik(int o, const double* x) const {
        double acc = 0.0;
        if (k == 0) { const float* w = &f[(size_t)o * n_in]; for (int c = 0; c < n_in; ++c) acc += x[c] * static_cast<double>(w[c]); return acc; }
        for (int gi = 0; gi < ng; ++gi) {
            const int c0 = gi * g, c1 = std::min(n_in, c0 + g);
            const double sk = s[(size_t)o * ng + gi], l = asim ? static_cast<double>(lo[(size_t)o * ng + gi]) : 0.0;
            for (int c = c0; c < c1; ++c) {
                const long long q = kode_ke((size_t)o * n_in + c);
                acc += x[c] * (asim ? l + static_cast<double>(q) * sk : static_cast<double>(q - qm) * sk);
            }
        }
        return acc;
    }
    // Nilai kanal o utk semua c ke out[c * langkah]; ekspresi double SAMA dgn titik()/nilai() -> nilai identik bit.
    inline void isi_kanal(int o, double* out, int langkah) const {
        if (k == 0) { const float* w = &f[(size_t)o * n_in]; for (int c = 0; c < n_in; ++c) out[(size_t)c * langkah] = static_cast<double>(w[c]); return; }
        for (int gi = 0; gi < ng; ++gi) {
            const int c0 = gi * g, c1 = std::min(n_in, c0 + g);
            const double sk = s[(size_t)o * ng + gi], l = asim ? static_cast<double>(lo[(size_t)o * ng + gi]) : 0.0;
            for (int c = c0; c < c1; ++c) {
                const long long q = kode_ke((size_t)o * n_in + c);
                out[(size_t)c * langkah] = asim ? l + static_cast<double>(q) * sk : static_cast<double>(q - qm) * sk;
            }
        }
    }
    size_t byte() const { return kode.size() + 4 * (s.size() + lo.size() + f.size()); }
};

struct QMat {
    std::vector<QSub> sub;
    std::vector<int> peta_sub, peta_baris;   // kosong = satu sub, kanal = baris sub; isi = emb "pecah"
    int n_kanal = 0, n_in = 0;
    inline const QSub& sb(int kanal, int& o) const {
        if (peta_sub.empty()) { o = kanal; return sub[0]; }
        o = peta_baris[kanal]; return sub[peta_sub[kanal]];
    }
    inline double nilai(int kanal, int c) const { int o; const QSub& s = sb(kanal, o); return s.nilai(o, c); }
    inline double titik(int kanal, const double* x) const { int o; const QSub& s = sb(kanal, o); return s.titik(o, x); }
    inline void isi_kanal(int kanal, double* out, int langkah) const { int o; const QSub& s = sb(kanal, o); s.isi_kanal(o, out, langkah); }
    size_t byte() const { size_t b = 4 * (peta_sub.size() + peta_baris.size()); for (auto& s : sub) b += s.byte(); return b; }
};

// Satu tensor berkas: vektor (float) atau matriks QMat.
struct QTensor { std::vector<float> vek; QMat mat; bool matriks = false; };

inline float alq_f16_f(uint16_t h) { return static_cast<float>(alq_f16(h)); }   // half -> float eksak

inline bool alq_baca_sub(AlqBaca& r, QSub& q) {
    const int kode = r.ambil<uint8_t>(); q.k = r.ambil<uint8_t>(); r.ambil<uint8_t>();
    const uint32_t g0 = r.ambil<uint32_t>(); q.n_out = (int)r.ambil<uint32_t>(); q.n_in = (int)r.ambil<uint32_t>();
    if (!r.ok || (kode != 1 && kode != 2) || q.k < 1 || q.k > 8) return false;
    q.asim = kode == 2; q.g = g0 ? (int)g0 : q.n_in; q.ng = (q.n_in + q.g - 1) / q.g; q.qm = (1LL << (q.k - 1)) - 1;
    q.s.resize((size_t)q.n_out * q.ng);
    for (auto& v : q.s) v = alq_f16_f(r.ambil<uint16_t>());
    if (q.asim) { q.lo.resize(q.s.size()); for (auto& v : q.lo) v = alq_f16_f(r.ambil<uint16_t>()); }
    const size_t nb = ((size_t)q.n_out * q.n_in * q.k + 7) / 8;
    if (!r.ok || r.i + nb > r.b.size()) return false;
    q.kode.assign(r.b.begin() + r.i, r.b.begin() + r.i + nb); r.i += nb;
    return true;
}

// Bentuk (baris, kolom) tiap tensor dalam urutan daftar_parameter, dihitung langsung dari cfg. Dulu lewat
// buat_model(): itu mengalokasikan model double PENUH (+gradien, ~144 MB di 9 jt) hanya untuk dibaca bentuknya,
// sehingga RAM puncak mode q 153 MB padahal bobotnya 6-9 MB. Kesamaan dgn buat_model diuji (uji_bentuk, 25 Des).
inline std::vector<std::pair<int, int>> bentuk_parameter(const ModelConfig& c) {
    const int D = c.d_model, F = c.d_ff, DH = c.d_model / c.n_head;
    std::vector<std::pair<int, int>> p = {{c.vocab_size, D}, {c.seq_len, D}, {1, D}, {1, D}, {1, c.vocab_size}};
    for (int l = 0; l < c.n_layer; ++l) {
        p.insert(p.end(), {{D, D}, {1, D}, {1, D}, {1, D}, {1, D}, {D, F}, {1, F}, {F, D}, {1, D}});
        for (int k = 0; k < 3 * c.n_head; ++k) p.push_back({D, DH});
    }
    return p;
}

// Baca seluruh berkas ALQUANT1 tanpa dekuantisasi. sumbu: 0 = W (n_in = baris tensor), 1 = emb/pos. Urutan = daftar_parameter.
inline bool muat_alq_kuant(const std::string& path, ModelConfig& cfg, std::vector<QTensor>& keluar) {
    std::ifstream f(path, std::ios::binary);
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 32 || std::memcmp(b.data(), "ALQUANT1", 8) != 0) return false;
    AlqBaca r{b}; r.i = 8;
    cfg = r.ambil<ModelConfig>();
    keluar.clear();
    const auto bentuk = bentuk_parameter(cfg);
    for (size_t ti = 0; ti < bentuk.size(); ++ti) {
        QTensor t; const int R = bentuk[ti].first, C = bentuk[ti].second;
        const bool vektor = (R == 1);
        const int kode = r.i < b.size() ? b[r.i] : -1;
        if (kode == 0) {
            r.i += 1;
            std::vector<float> v((size_t)R * C);
            for (auto& x : v) x = alq_f16_f(r.ambil<uint16_t>());
            if (vektor) t.vek = std::move(v);
            else {   // matriks f16 -> QSub float, kanal-mayor
                const bool emb_pos = (ti < 2);   // emb_karakter, emb_posisi
                QSub s; s.k = 0; s.n_out = emb_pos ? R : C; s.n_in = emb_pos ? C : R; s.f.resize(v.size());
                for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j)
                    s.f[emb_pos ? (size_t)i * C + j : (size_t)j * R + i] = v[(size_t)i * C + j];
                t.matriks = true; t.mat.sub.push_back(std::move(s));
            }
        } else if (kode == 1 || kode == 2) {
            QSub s; if (!alq_baca_sub(r, s)) return false;
            t.matriks = true; t.mat.sub.push_back(std::move(s));
        } else if (kode == 3) {
            r.i += 1;
            const uint32_t n = r.ambil<uint32_t>();
            if (!r.ok || (int)n != R) return false;
            t.mat.peta_sub.resize(n); t.mat.peta_baris.resize(n);
            int na = 0, ns = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const bool atas = (b[r.i + (i >> 3)] >> (i & 7)) & 1;
                t.mat.peta_sub[i] = atas ? 0 : 1; t.mat.peta_baris[i] = atas ? na++ : ns++;
            }
            r.i += (n + 7) / 8;
            QSub a, s2; if (!alq_baca_sub(r, a) || !alq_baca_sub(r, s2)) return false;
            t.matriks = true; t.mat.sub.push_back(std::move(a)); t.mat.sub.push_back(std::move(s2));
        } else return false;
        if (t.matriks) { t.mat.n_kanal = t.mat.peta_sub.empty() ? t.mat.sub[0].n_out : R; t.mat.n_in = t.mat.sub[0].n_in; }
        if (!r.ok) return false;
        keluar.push_back(std::move(t));
    }
    return r.ok && r.i == b.size();
}
