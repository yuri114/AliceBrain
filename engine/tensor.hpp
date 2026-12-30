// Engine autodiff -- diadaptasi LANGSUNG dari NeuralNetLearning/10_multihead_layernorm/mha.cpp
// (yang sudah lolos gradient check ~1e-11 dan hasil training-nya diverifikasi ulang di sesi ini).
//
// PENTING: rumus matematika di sini TIDAK DIUBAH sama sekali dari mha.cpp -- perubahan
// SATU-SATUNYA adalah nambah `#pragma omp parallel for` di loop terluar matmul() dan
// layer_norm_baris() (dua operasi yang paling dominan biaya komputasinya), plus flag
// compile -fopenmp. Kalau ada perbedaan hasil numerik dari mha.cpp di corpus yang sama,
// itu BUG di paralelisasi ini, bukan di logikanya -- karena itu ada verifikasi
// benchmark before/after di tokenizer_dan_engine_verifikasi.cpp sebelum dipakai serius.

#pragma once

#include <vector>
#include <memory>
#include <functional>
#include <unordered_set>
#include <cmath>
#include <random>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Tensor {
    int rows = 0, cols = 0;
    std::vector<double> nilai;
    std::vector<double> grad;
    std::vector<std::shared_ptr<Tensor>> induk;
    std::function<void()> backward_lokal;
};
using TensorPtr = std::shared_ptr<Tensor>;

inline TensorPtr buat_tensor(int rows, int cols, std::vector<double> nilai_datar) {
    auto t = std::make_shared<Tensor>();
    t->rows = rows;
    t->cols = cols;
    t->nilai = std::move(nilai_datar);
    t->grad.assign(static_cast<size_t>(rows) * cols, 0.0);
    return t;
}

inline int baris(const TensorPtr& t) { return t->rows; }
inline int kolom(const TensorPtr& t) { return t->cols; }

// Ambang batas ukuran sebelum OpenMP dipakai -- DIUKUR, bukan ditebak.
// Riwayat 2 iterasi (lihat engine/train_1block_regression.cpp dan
// engine/train_bigmodel_test.cpp buat angka lengkapnya):
//   1. Pertama coba parallel-for cuma di loop TERLUAR (i, dibatasi jumlah
//      baris output m) tanpa syarat -- di skala toy (D_MODEL=32, m=SEQ_LEN=25)
//      overhead spawn/sync thread bikin training 11.8x LEBIH LAMBAT (485s vs
//      41s, 25 epoch sama). Ditambah threshold `if(besar)` pakai m*n (ukuran
//      OUTPUT) -- toy scale jadi cepat lagi (46s), tapi...
//   2. ...pas dites di D_MODEL=256 (matrix jauh lebih lebar), TERNYATA masih
//      nyaris 0 speedup (145.87s vs 144.80s single-threaded)! Sebabnya:
//      paralelisasi cuma di `i` (dibatasi m=SEQ_LEN=25, TETAP kecil walau
//      D_MODEL naik), dan threshold m*n make output SIZE, bukan biaya FLOP
//      sebenarnya (m*k*n) -- matmul (25x256)@(256x512) FLOP-nya ~3.3 juta,
//      tapi ukuran output cuma 25*512=12800, di bawah threshold lama.
//   FIX: parallelize collapse(2) di (i,j) -- BUKAN (i,p) -- karena tiap
//   (i,j) nulis SATU elemen hasil[i*n+j] yang unik (aman dari race),
//   dan jumlah unit kerja paralel jadi m*n (bukan cuma m), yang BENERAN
//   naik seiring D_MODEL/D_FF membesar. Threshold sekarang pakai m*k*n
//   (proxy FLOP asli), bukan m*n (ukuran output).
constexpr long long AMBANG_OMP_FLOP = 2'000'000;  // ~2 juta operasi kali-tambah

// === matmul: SATU-SATUNYA perubahan dari mha.cpp adalah pragma omp bersyarat
// + urutan loop forward diubah (i,j,p) dari (i,p,j) SUPAYA collapse(2) di
// (i,j) aman -- backward TIDAK perlu diubah urutannya, sudah aman apa adanya.
//
// CATATAN migrasi MSVC: awalnya pakai collapse(2), tapi MSVC /openmp:llvm
// nolak collapse() di 2 loop backward (di dalam lambda backward_lokal) --
// errornya "bound...gak sesuai spesifikasi OpenMP", ketauan variabel
// m/k/n yang diakses lewat closure capture (bukan local biasa kayak di
// forward) gak dianggap "invariant" yang valid buat collapse() versi MSVC
// ini. Diganti flatten (index gabungan idx, dipecah balik div/modulo) di
// SEMUA 3 loop (bukan cuma yang 2 backward, biar konsisten) -- OpenMP 2.0
// polos (`parallel for` tanpa collapse), didukung SEMUA compiler (g++,
// MSVC classic, MSVC llvm). Diverifikasi bit-identik lawan versi collapse(2)
// lama sebelum diganti (lihat engine_gpu/test_msvc_tensor.cpp). ===
inline TensorPtr matmul(const TensorPtr& a, const TensorPtr& b) {
    int m = a->rows, k = a->cols, n = b->cols;
    std::vector<double> hasil(static_cast<size_t>(m) * n, 0.0);
    bool besar = (static_cast<long long>(m) * k * n >= AMBANG_OMP_FLOP);
    int total_ij = m * n;
    #pragma omp parallel for if(besar)
    for (int idx = 0; idx < total_ij; ++idx) {
        int i = idx / n, j = idx % n;
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += a->nilai[i * k + p] * b->nilai[p * n + j];
        hasil[i * n + j] = s;
    }
    auto out = buat_tensor(m, n, std::move(hasil));
    out->induk = {a, b};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, b, out_raw, m, k, n, besar]() {
        // (i,p) tiap iterasi nulis SATU elemen a->grad[i*k+p] yang unik -- aman diparalel apa adanya.
        int total_ik = m * k;
        #pragma omp parallel for if(besar)
        for (int idx = 0; idx < total_ik; ++idx) {
            int i = idx / k, p = idx % k;
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += out_raw->grad[i * n + j] * b->nilai[p * n + j];
            a->grad[i * k + p] += s;
        }
        // (p,j) tiap iterasi nulis SATU elemen b->grad[p*n+j] yang unik -- aman diparalel apa adanya.
        int total_kn = k * n;
        #pragma omp parallel for if(besar)
        for (int idx = 0; idx < total_kn; ++idx) {
            int p = idx / n, j = idx % n;
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += a->nilai[i * k + p] * out_raw->grad[i * n + j];
            b->grad[p * n + j] += s;
        }
    };
    return out;
}

inline TensorPtr tambah(const TensorPtr& a, const TensorPtr& b) {
    int m = a->rows, n = a->cols;
    bool b_disebar = (b->rows == 1 && m > 1);
    std::vector<double> hasil(static_cast<size_t>(m) * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) hasil[i * n + j] = a->nilai[i * n + j] + b->nilai[(b_disebar ? 0 : i) * n + j];
    auto out = buat_tensor(m, n, std::move(hasil));
    out->induk = {a, b};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, b, out_raw, m, n, b_disebar]() {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                a->grad[i * n + j] += out_raw->grad[i * n + j];
                b->grad[(b_disebar ? 0 : i) * n + j] += out_raw->grad[i * n + j];
            }
    };
    return out;
}

inline TensorPtr transpos(const TensorPtr& a) {
    int m = a->rows, n = a->cols;
    std::vector<double> hasil(static_cast<size_t>(n) * m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) hasil[j * m + i] = a->nilai[i * n + j];
    auto out = buat_tensor(n, m, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw, m, n]() {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) a->grad[i * n + j] += out_raw->grad[j * m + i];
    };
    return out;
}

inline TensorPtr softmax_baris(const TensorPtr& a) {
    int m = a->rows, n = a->cols;
    std::vector<double> hasil(static_cast<size_t>(m) * n);
    for (int i = 0; i < m; ++i) {
        double maxv = a->nilai[i * n];
        for (int j = 1; j < n; ++j) maxv = std::max(maxv, a->nilai[i * n + j]);
        double jumlah = 0.0;
        for (int j = 0; j < n; ++j) {
            hasil[i * n + j] = std::exp(a->nilai[i * n + j] - maxv);
            jumlah += hasil[i * n + j];
        }
        for (int j = 0; j < n; ++j) hasil[i * n + j] /= jumlah;
    }
    auto out = buat_tensor(m, n, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw, m, n]() {
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int k = 0; k < n; ++k) {
                    double delta = (j == k) ? 1.0 : 0.0;
                    s += out_raw->grad[i * n + k] * out_raw->nilai[i * n + k] * (delta - out_raw->nilai[i * n + j]);
                }
                a->grad[i * n + j] += s;
            }
        }
    };
    return out;
}

inline TensorPtr kali_skalar(const TensorPtr& a, double skalar) {
    std::vector<double> hasil(a->nilai.size());
    for (size_t idx = 0; idx < hasil.size(); ++idx) hasil[idx] = a->nilai[idx] * skalar;
    auto out = buat_tensor(a->rows, a->cols, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw, skalar]() {
        for (size_t idx = 0; idx < a->grad.size(); ++idx) a->grad[idx] += out_raw->grad[idx] * skalar;
    };
    return out;
}

inline TensorPtr relu_tensor(const TensorPtr& a) {
    std::vector<double> hasil(a->nilai.size());
    for (size_t idx = 0; idx < hasil.size(); ++idx) hasil[idx] = std::max(0.0, a->nilai[idx]);
    auto out = buat_tensor(a->rows, a->cols, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw]() {
        for (size_t idx = 0; idx < a->grad.size(); ++idx) {
            a->grad[idx] += out_raw->grad[idx] * (a->nilai[idx] > 0.0 ? 1.0 : 0.0);
        }
    };
    return out;
}

// SwiGLU (A3, 30 Des 2026; Shazeer 2020): a = [baris x 2F], kolom 0..F-1 = gerbang g, F..2F-1 = naik u.
// keluaran [baris x F] = silu(g) * u, silu(g) = g * sigmoid(g).
// Turunan: du = dh * silu(g);  dg = dh * u * s * (1 + g * (1 - s)),  s = sigmoid(g).
inline TensorPtr swiglu_tensor(const TensorPtr& a) {
    const int R = a->rows, F = a->cols / 2;
    std::vector<double> hasil(static_cast<size_t>(R) * F);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < F; ++j) {
            const double g = a->nilai[(size_t)r * 2 * F + j], u = a->nilai[(size_t)r * 2 * F + F + j];
            hasil[(size_t)r * F + j] = g / (1.0 + std::exp(-g)) * u;
        }
    auto out = buat_tensor(R, F, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw, R, F]() {
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < F; ++j) {
                const size_t ig = (size_t)r * 2 * F + j, iu = ig + F;
                const double g = a->nilai[ig], u = a->nilai[iu], dh = out_raw->grad[(size_t)r * F + j];
                const double s = 1.0 / (1.0 + std::exp(-g));
                a->grad[iu] += dh * g * s;
                a->grad[ig] += dh * u * s * (1.0 + g * (1.0 - s));
            }
    };
    return out;
}

// RoPE (A4, 30 Des 2026; Su dkk. 2021): a = [T x d_head], baris = POSISI t (0..T-1) dalam urutan. Pasangan bersebelahan
// (2i, 2i+1), i < n_rot/2, diputar sudut t * theta_i, theta_i = basis^(-2i/n_rot); kolom >= n_rot lewat apa adanya
// (d_head ganjil 89 -> n_rot 88, kolom 88 tak diputar). Putaran ortogonal -> mundur = putaran sudut -t (transposnya).
inline double rope_theta(int i, int n_rot, double basis = 10000.0) {
    return std::pow(basis, -2.0 * i / static_cast<double>(n_rot));
}
inline TensorPtr rope_tensor(const TensorPtr& a, int n_rot) {
    const int T = a->rows, C = a->cols, P = n_rot / 2;
    std::vector<double> hasil(a->nilai);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < P; ++i) {
            const double sud = t * rope_theta(i, n_rot), c = std::cos(sud), s = std::sin(sud);
            const size_t k = (size_t)t * C + 2 * i;
            const double x0 = a->nilai[k], x1 = a->nilai[k + 1];
            hasil[k] = x0 * c - x1 * s;
            hasil[k + 1] = x0 * s + x1 * c;
        }
    auto out = buat_tensor(T, C, std::move(hasil));
    out->induk = {a};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, out_raw, T, C, P, n_rot]() {
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < P; ++i) {
                const double sud = t * rope_theta(i, n_rot), c = std::cos(sud), s = std::sin(sud);
                const size_t k = (size_t)t * C + 2 * i;
                const double g0 = out_raw->grad[k], g1 = out_raw->grad[k + 1];
                a->grad[k] += g0 * c + g1 * s;
                a->grad[k + 1] += -g0 * s + g1 * c;
            }
            for (int j = 2 * P; j < C; ++j) a->grad[(size_t)t * C + j] += out_raw->grad[(size_t)t * C + j];
        }
    };
    return out;
}

inline TensorPtr ambil_baris(const TensorPtr& tabel, int idx) {
    int n = tabel->cols;
    std::vector<double> hasil(tabel->nilai.begin() + static_cast<size_t>(idx) * n,
                               tabel->nilai.begin() + static_cast<size_t>(idx + 1) * n);
    auto out = buat_tensor(1, n, std::move(hasil));
    out->induk = {tabel};
    Tensor* out_raw = out.get();
    out->backward_lokal = [tabel, out_raw, idx, n]() {
        for (int j = 0; j < n; ++j) tabel->grad[static_cast<size_t>(idx) * n + j] += out_raw->grad[j];
    };
    return out;
}

inline TensorPtr gabung_baris(const std::vector<TensorPtr>& daftar) {
    int n = daftar[0]->cols;
    int m = static_cast<int>(daftar.size());
    std::vector<double> hasil(static_cast<size_t>(m) * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) hasil[i * n + j] = daftar[i]->nilai[j];
    auto out = buat_tensor(m, n, std::move(hasil));
    out->induk = daftar;
    Tensor* out_raw = out.get();
    out->backward_lokal = [daftar, out_raw, m, n]() {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) daftar[i]->grad[j] += out_raw->grad[i * n + j];
    };
    return out;
}

inline TensorPtr gabung_kolom(const std::vector<TensorPtr>& daftar) {
    int m = daftar[0]->rows;
    int n_total = 0;
    for (auto& t : daftar) n_total += t->cols;
    std::vector<int> offset(daftar.size());
    int off = 0;
    for (size_t k = 0; k < daftar.size(); ++k) {
        offset[k] = off;
        off += daftar[k]->cols;
    }
    std::vector<double> hasil(static_cast<size_t>(m) * n_total);
    for (int i = 0; i < m; ++i)
        for (size_t k = 0; k < daftar.size(); ++k) {
            int nk = daftar[k]->cols;
            for (int j = 0; j < nk; ++j) hasil[i * n_total + offset[k] + j] = daftar[k]->nilai[i * nk + j];
        }
    auto out = buat_tensor(m, n_total, std::move(hasil));
    out->induk = daftar;
    Tensor* out_raw = out.get();
    out->backward_lokal = [daftar, out_raw, m, n_total, offset]() {
        for (int i = 0; i < m; ++i)
            for (size_t k = 0; k < daftar.size(); ++k) {
                int nk = daftar[k]->cols;
                for (int j = 0; j < nk; ++j) daftar[k]->grad[i * nk + j] += out_raw->grad[i * n_total + offset[k] + j];
            }
    };
    return out;
}

// === layer_norm_baris: SATU-SATUNYA perubahan dari mha.cpp adalah pragma omp bersyarat.
// CATATAN: paralelisasi di sini masih dibatasi baris (m=SEQ_LEN, gak ikut membesar
// seiring D_MODEL) -- limitasi sama kayak matmul versi pertama. Dibiarkan apa
// adanya buat sekarang karena biaya layer_norm (O(m*n)) jauh lebih kecil dari
// matmul (O(m*k*n)), bukan penyumbang biaya dominan -- revisit kalau terbukti
// jadi bottleneck nyata setelah N_LAYER/corpus asli diukur. ===
// rms=true (A2, 27 Des 2026): RMSNorm -- tanpa pengurangan rata-rata dan tanpa beta (beta tetap ada di checkpoint, bernilai 0,
// gradiennya tidak diisi). xhat = x / sqrt(mean(x^2) + eps); dx = invstd/n * (n*dxhat - xhat*sum(dxhat*xhat)).
inline TensorPtr layer_norm_baris(const TensorPtr& a, const TensorPtr& gamma, const TensorPtr& beta, bool rms = false) {
    const double eps = 1e-5;
    int m = a->rows, n = a->cols;
    bool besar = (static_cast<long long>(m) * n >= AMBANG_OMP_FLOP);
    std::vector<double> hasil(static_cast<size_t>(m) * n);
    std::vector<double> invstd_arr(m);
    std::vector<double> xhat(static_cast<size_t>(m) * n);
    #pragma omp parallel for if(besar)
    for (int i = 0; i < m; ++i) {
        double mean = 0.0;
        if (!rms) {
            for (int j = 0; j < n; ++j) mean += a->nilai[i * n + j];
            mean /= n;
        }
        double var = 0.0;
        for (int j = 0; j < n; ++j) {
            double d = a->nilai[i * n + j] - mean;
            var += d * d;
        }
        var /= n;
        double invstd = 1.0 / std::sqrt(var + eps);
        invstd_arr[i] = invstd;
        for (int j = 0; j < n; ++j) {
            double xh = (a->nilai[i * n + j] - mean) * invstd;
            xhat[i * n + j] = xh;
            hasil[i * n + j] = rms ? gamma->nilai[j] * xh : gamma->nilai[j] * xh + beta->nilai[j];
        }
    }
    auto out = buat_tensor(m, n, std::move(hasil));
    out->induk = {a, gamma, beta};
    Tensor* out_raw = out.get();
    out->backward_lokal = [a, gamma, beta, out_raw, m, n, invstd_arr = std::move(invstd_arr), xhat = std::move(xhat), besar, rms]() {
        #pragma omp parallel for if(besar)
        for (int j = 0; j < n; ++j) {
            double dgamma = 0.0, dbeta = 0.0;
            for (int i = 0; i < m; ++i) {
                dgamma += out_raw->grad[i * n + j] * xhat[i * n + j];
                dbeta += out_raw->grad[i * n + j];
            }
            gamma->grad[j] += dgamma;
            if (!rms) beta->grad[j] += dbeta;
        }
        #pragma omp parallel for if(besar)
        for (int i = 0; i < m; ++i) {
            double invstd = invstd_arr[i];
            std::vector<double> dxhat(n);
            double sum_dxhat = 0.0, sum_dxhat_xhat = 0.0;
            for (int j = 0; j < n; ++j) {
                dxhat[j] = out_raw->grad[i * n + j] * gamma->nilai[j];
                sum_dxhat += dxhat[j];
                sum_dxhat_xhat += dxhat[j] * xhat[i * n + j];
            }
            if (rms) sum_dxhat = 0.0;
            for (int j = 0; j < n; ++j) {
                a->grad[i * n + j] +=
                    (invstd / n) * (n * dxhat[j] - sum_dxhat - xhat[i * n + j] * sum_dxhat_xhat);
            }
        }
    };
    return out;
}

// Ditemukan via profiling nyata (bench_train.cpp, config asli vocab=8000/
// seq_len=64/n_layer=2): fungsi ini SENDIRIAN makan 41% waktu per chunk --
// LEBIH BESAR dari forward (21%) atau backward (28%) SELURUH model. Sebabnya
// BUKAN jumlah operasi (m*n=512rb, di bawah AMBANG_OMP_FLOP yang dikalibrasi
// buat FMA matmul) tapi JENIS operasinya DI LOOP FORWARD: 512rb panggilan
// std::exp() -- transcendental, jauh lebih mahal dari kali-tambah biasa
// (~10-20x), makanya butuh threshold LEBIH RENDAH sendiri (AMBANG_OMP_EXP).
// Loop BACKWARD-nya beda karakter -- cuma kali-kurang-tambah sederhana kayak
// matmul, jadi threshold-nya WAJIB pakai AMBANG_OMP_FLOP yang sama (bukan
// AMBANG_OMP_EXP) -- pas dicoba pakai threshold rendah yang sama, backward
// malah lebih LAMBAT (thread spawn overhead gak sebanding kerja yang murah
// per elemen, ulangan dari pelajaran OpenMP toy-scale sebelumnya). Perbaikan
// kedua: closure backward_lokal sebelumnya nangkep `probs` BY VALUE (nyalin
// ulang vector 4MB tiap panggilan) -- diganti move, gak perlu disalin karena
// `probs` gak dipakai lagi di luar closure ini.
constexpr long long AMBANG_OMP_EXP = 200'000;

inline TensorPtr cross_entropy_baris(const TensorPtr& logits, const std::vector<int>& target) {
    int m = logits->rows, n = logits->cols;
    bool besar_exp = (static_cast<long long>(m) * n >= AMBANG_OMP_EXP);
    bool besar_fma = (static_cast<long long>(m) * n >= AMBANG_OMP_FLOP);
    std::vector<double> probs(static_cast<size_t>(m) * n);
    double total_loss = 0.0;
    #pragma omp parallel for reduction(+:total_loss) if(besar_exp)
    for (int i = 0; i < m; ++i) {
        double maxv = logits->nilai[i * n];
        for (int j = 1; j < n; ++j) maxv = std::max(maxv, logits->nilai[i * n + j]);
        double jumlah = 0.0;
        for (int j = 0; j < n; ++j) {
            probs[i * n + j] = std::exp(logits->nilai[i * n + j] - maxv);
            jumlah += probs[i * n + j];
        }
        for (int j = 0; j < n; ++j) probs[i * n + j] /= jumlah;
        total_loss += -std::log(std::max(probs[i * n + target[i]], 1e-12));
    }
    auto out = buat_tensor(1, 1, {total_loss});
    out->induk = {logits};
    Tensor* out_raw = out.get();
    out->backward_lokal = [logits, out_raw, probs = std::move(probs), target, m, n, besar_fma]() {
        #pragma omp parallel for if(besar_fma)
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double delta = (j == target[i]) ? 1.0 : 0.0;
                logits->grad[i * n + j] += out_raw->grad[0] * (probs[i * n + j] - delta);
            }
    };
    return out;
}

inline void backward(const TensorPtr& root) {
    std::vector<TensorPtr> urutan;
    std::unordered_set<Tensor*> terkunjungi;
    std::function<void(const TensorPtr&)> dfs = [&](const TensorPtr& t) {
        if (terkunjungi.count(t.get())) return;
        terkunjungi.insert(t.get());
        for (auto& induk : t->induk) dfs(induk);
        urutan.push_back(t);
    };
    dfs(root);
    std::fill(root->grad.begin(), root->grad.end(), 1.0);
    for (auto it = urutan.rbegin(); it != urutan.rend(); ++it) {
        if ((*it)->backward_lokal) (*it)->backward_lokal();
    }
}

inline void nolkan_grad(std::vector<TensorPtr>& parameter) {
    for (auto& p : parameter) std::fill(p->grad.begin(), p->grad.end(), 0.0);
}

inline TensorPtr buat_parameter_acak(int m, int n, std::mt19937& rng, double skala = 0.1) {
    std::uniform_real_distribution<double> acak(-skala, skala);
    std::vector<double> nilai(static_cast<size_t>(m) * n);
    for (double& v : nilai) v = acak(rng);
    return buat_tensor(m, n, std::move(nilai));
}

inline TensorPtr buat_causal_mask(int seq_len) {
    std::vector<double> m(static_cast<size_t>(seq_len) * seq_len, 0.0);
    for (int i = 0; i < seq_len; ++i)
        for (int j = 0; j < seq_len; ++j)
            if (j > i) m[i * seq_len + j] = -1e9;
    return buat_tensor(seq_len, seq_len, std::move(m));
}

struct AdagradState {
    std::vector<double> akumulasi;
};
inline void adagrad_step(TensorPtr& param, AdagradState& state, double lr) {
    if (state.akumulasi.empty()) state.akumulasi.assign(param->nilai.size(), 0.0);
    for (size_t idx = 0; idx < param->nilai.size(); ++idx) {
        state.akumulasi[idx] += param->grad[idx] * param->grad[idx];
        param->nilai[idx] -= lr * param->grad[idx] / (std::sqrt(state.akumulasi[idx]) + 1e-8);
    }
}

// === Adam ===
// AdaGrad punya kelemahan terkenal: `akumulasi` cuma NAIK (jumlah kuadrat
// gradien, tidak pernah turun), jadi learning rate efektif meluruh terus
// sampai training macet -- RMSProp & Adam memang diciptakan untuk itu.
// Adam memakai rata-rata bergerak eksponensial (beta2) sehingga "melupakan"
// gradien lama, plus momentum (beta1).
//
// Catatan pemakaian: lr Adam JAUH lebih kecil dari AdaGrad -- konvensi
// transformer ~1e-3, sementara AdaGrad di proyek ini pakai 0,05. Koreksi bias
// (`langkah_t`) WAJIB dimulai dari 1, bukan 0.
struct AdamState {
    std::vector<double> m, v;  // m = momentum, v = rata-rata kuadrat gradien
};
// `weight_decay` > 0 menjadikan ini AdamW (decoupled weight decay) -- suku
// peluruhannya ditambahkan LANGSUNG ke parameter, BUKAN lewat gradien.
// Bedanya penting: kalau lewat gradien, suku itu ikut dibagi sqrt(v) sehingga
// kekuatan regularisasinya jadi tidak seragam antar parameter. AdamW inilah
// optimizer standar LLM modern, bukan Adam polos.
//
// Konvensi: weight decay TIDAK diterapkan ke bias & parameter LayerNorm --
// keduanya bukan sumber overfitting dan meredamnya justru merusak kalibrasi
// skala. Pemilihannya dilakukan di sisi pemanggil.
inline void adam_step(TensorPtr& param, AdamState& state, double lr, int langkah_t,
                       double weight_decay = 0.0,
                       double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8) {
    if (state.m.empty()) {
        state.m.assign(param->nilai.size(), 0.0);
        state.v.assign(param->nilai.size(), 0.0);
    }
    double koreksi1 = 1.0 - std::pow(beta1, langkah_t);
    double koreksi2 = 1.0 - std::pow(beta2, langkah_t);
    for (size_t idx = 0; idx < param->nilai.size(); ++idx) {
        double g = param->grad[idx];
        state.m[idx] = beta1 * state.m[idx] + (1.0 - beta1) * g;
        state.v[idx] = beta2 * state.v[idx] + (1.0 - beta2) * g * g;
        double langkah_adam = (state.m[idx] / koreksi1) / (std::sqrt(state.v[idx] / koreksi2) + eps);
        param->nilai[idx] -= lr * (langkah_adam + weight_decay * param->nilai[idx]);
    }
}

// Gradient clipping norma-global + learning rate warmup -- pendamping standar
// Adam. Warmup menahan lr tetap kecil di awal, saat state optimizer (v) belum
// sempat konvergen dan update paling rawan meleset.
inline double hitung_grad_norm(std::vector<TensorPtr>& parameter) {
    double s = 0.0;
    for (auto& p : parameter) for (double g : p->grad) s += g * g;
    return std::sqrt(s);
}
inline void clip_grad_norm(std::vector<TensorPtr>& parameter, double max_norm) {
    double norm = hitung_grad_norm(parameter);
    if (norm <= max_norm || norm == 0.0) return;
    double skala = max_norm / norm;
    for (auto& p : parameter) for (double& g : p->grad) g *= skala;
}
inline double lr_dengan_warmup(double lr_dasar, int langkah, int langkah_warmup) {
    if (langkah_warmup <= 0) return lr_dasar;
    return lr_dasar * std::min(1.0, (langkah + 1.0) / langkah_warmup);
}

// Warmup + peluruhan cosine -- pendamping WAJIB Adam dalam praktik produksi.
// Alasannya terukur di proyek ini (A4): Adam dengan lr KONSTAN sesudah warmup
// konvergen jauh lebih cepat di awal tapi MANDEK di akhir (memantul di sekitar
// minimum, tidak mengendap), sementara AdaGrad punya peluruhan bawaan lewat
// akumulatornya yang hanya naik. Cosine memberi Adam peluruhan itu secara
// eksplisit: turun mulus dari lr_dasar ke lr_dasar*rasio_min.
inline double lr_cosine_dengan_warmup(double lr_dasar, int langkah, int langkah_warmup,
                                       int total_langkah, double rasio_min = 0.05) {
    if (langkah < langkah_warmup) return lr_dasar * (langkah + 1.0) / std::max(1, langkah_warmup);
    int sisa = std::max(1, total_langkah - langkah_warmup);
    double p = static_cast<double>(langkah - langkah_warmup) / sisa;
    p = std::min(1.0, std::max(0.0, p));
    const double PI = 3.14159265358979323846;
    double faktor = rasio_min + (1.0 - rasio_min) * 0.5 * (1.0 + std::cos(PI * p));
    return lr_dasar * faktor;
}
