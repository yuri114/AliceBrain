// Dua operasi yang dibutuhkan objektif CONTRASTIVE, yang belum ada di tensor.hpp.
//
// KENAPA BERKAS TERPISAH
// ----------------------
// `engine/tensor.hpp` sudah lolos gradient check ~1e-11 dan hasil training-nya
// diverifikasi ulang lintas CPU/GPU. Menambahkan operasi baru langsung ke dalamnya
// berarti menaruh kode yang belum teruji di berkas yang justru jadi acuan kebenaran.
// Di sini ia berdiri sendiri: kalau salah, yang salah cuma berkas ini.
//
// KENAPA DUA OPERASI INI
// ----------------------
// Uji 14 Sep 2026 (lihat HASIL_EKSPERIMEN.md 2f) menemukan bahwa yang mengikat tugas
// "hubungkan dua teks" bukan kapasitas melainkan OBJEKTIF: mengganti loss dari prediksi
// token berikutnya jadi contrastive menaikkan akurasi 34,0% -> 49,5% di model yang
// IDENTIK sampai ke jumlah parameternya, sementara menaikkan parameter 4x lipat memberi
// nol. Temuan itu didapat lewat prototipe PyTorch (`latih_semantik.py`); berkas ini
// memindahkannya ke engine C++ yang jadi jalur produksi proyek ini.
//
// Objektif contrastive butuh vektor KALIMAT, sementara engine cuma menghasilkan
// representasi PER TOKEN. Jaraknya dijembatani dua operasi:
//
//   rerata_bermask : (T, d) -> (1, d)   rerata atas token yang BUKAN padding
//   normalisasi_l2 : (1, d) -> (1, d)   dijadikan vektor satuan
//
// Sisa objektifnya memakai operasi yang SUDAH ADA dan sudah terverifikasi:
//   skor     = matmul(q, transpos(kandidat))        -> (1, K)
//   skor     = kali_skalar(skor, 1/suhu)
//   loss     = cross_entropy_baris(skor, {label})
//
// KENAPA MASK, BUKAN SEKADAR RERATA SELURUH BARIS
// -----------------------------------------------
// Kueri dan kandidat panjangnya berbeda-beda, jadi tensornya dipad sampai panjang tetap.
// Merata-ratakan seluruh baris berarti mencampurkan token padding ke dalam vektor
// kalimat -- kalimat pendek akan didominasi padding dan dua kalimat pendek yang berbeda
// akan terlihat MIRIP hanya karena sama-sama banyak padding-nya. Itu jalan pintas yang
// akan terbaca sebagai "model memahami makna" padahal ia membaca panjang kalimat.
// Pelajaran yang sama sudah pernah menggigit proyek ini: uji PILIH yang terbaca 98%
// ternyata bisa dilalui dengan aturan posisi, bukan pemahaman.
#pragma once
#include <cmath>
#include <vector>

#include "tensor.hpp"

// Rerata atas `panjang` baris pertama. Keluaran (1, d).
inline TensorPtr rerata_bermask(const TensorPtr& x, int panjang) {
    const int T = x->rows, d = x->cols;
    if (panjang < 1) panjang = 1;
    if (panjang > T) panjang = T;

    auto out = buat_tensor(1, d, std::vector<double>(d, 0.0));
    const double inv = 1.0 / panjang;
    for (int i = 0; i < panjang; ++i)
        for (int j = 0; j < d; ++j) out->nilai[j] += x->nilai[i * d + j] * inv;

    out->induk = {x};
    Tensor* out_raw = out.get();
    out->backward_lokal = [x, out_raw, panjang, d, inv]() {
        // Tiap baris i < panjang menerima bagian yang SAMA; baris >= panjang tidak
        // menerima apa pun -- itulah yang membuat padding tidak ikut dipelajari.
        for (int i = 0; i < panjang; ++i)
            for (int j = 0; j < d; ++j) x->grad[i * d + j] += out_raw->grad[j] * inv;
    };
    return out;
}

// Rerata atas RENTANG posisi [awal, akhir), bukan [0, panjang).
//
// KENAPA ADA -- diukur, bukan gaya (21 Sep 2026)
// ----------------------------------------------
// Di cross-encoder, ketiga urutan satu blok berbentuk [kueri, PEMISAH, kandidat] dan
// berbagi KUERI YANG SAMA PERSIS. Merata-ratakan seluruh urutan membuat sekitar separuh
// isi tiap vektor identik antar kandidat, sehingga perbedaan yang menentukan jawaban
// terencerkan sebelum skor dihitung. Terukur pada panjang khas (kueri 14, kandidat 14):
//
//     kemiripan antar vektor kandidat (kosinus):
//       bi-encoder    : +0,15  -0,04  -0,08   <- hampir ortogonal
//       cross-encoder : +0,56  +0,45  +0,42   <- separuh isinya sama
//
// Dengan merata-ratakan HANYA bagian kandidat, posisi kueri tetap ikut forward -- jadi
// attention tetap mempertemukan keduanya, yang memang seluruh alasan cross-encoder ada --
// tapi bagian yang identik tidak lagi masuk ke rata-rata.
//
// Gradient hanya mengalir ke baris di dalam rentang. Baris kueri TETAP menerima gradient,
// tapi lewat attention di dalam batang, bukan lewat operasi ini.
inline TensorPtr rerata_rentang(const TensorPtr& x, int awal, int akhir) {
    const int T = x->rows, d = x->cols;
    if (awal < 0) awal = 0;
    if (akhir > T) akhir = T;
    if (akhir <= awal) akhir = awal + 1;      // rentang kosong tidak berarti; ambil satu
    if (akhir > T) { akhir = T; awal = T - 1; }

    auto out = buat_tensor(1, d, std::vector<double>(d, 0.0));
    const int n = akhir - awal;
    const double inv = 1.0 / n;
    for (int i = awal; i < akhir; ++i)
        for (int j = 0; j < d; ++j) out->nilai[j] += x->nilai[i * d + j] * inv;

    out->induk = {x};
    Tensor* out_raw = out.get();
    out->backward_lokal = [x, out_raw, awal, akhir, d, inv]() {
        for (int i = awal; i < akhir; ++i)
            for (int j = 0; j < d; ++j) x->grad[i * d + j] += out_raw->grad[j] * inv;
    };
    return out;
}

// Normalisasi L2 satu baris. Keluaran (1, d) dengan panjang 1.
//
// Turunannya:  dL/dv = (g - out * (g . out)) / ||v||
// Diturunkan dari out = v/||v||; suku kedua membuang komponen gradient yang searah
// dengan vektornya sendiri -- memang harus, karena mengubah PANJANG v tidak mengubah
// keluaran sama sekali.
inline TensorPtr normalisasi_l2(const TensorPtr& v, double eps = 1e-12) {
    const int d = v->cols;
    double kuadrat = 0.0;
    for (int j = 0; j < d; ++j) kuadrat += v->nilai[j] * v->nilai[j];
    const double norma = std::sqrt(kuadrat) + eps;

    auto out = buat_tensor(1, d, std::vector<double>(d, 0.0));
    for (int j = 0; j < d; ++j) out->nilai[j] = v->nilai[j] / norma;

    out->induk = {v};
    Tensor* out_raw = out.get();
    out->backward_lokal = [v, out_raw, d, norma]() {
        double g_dot_out = 0.0;
        for (int j = 0; j < d; ++j) g_dot_out += out_raw->grad[j] * out_raw->nilai[j];
        for (int j = 0; j < d; ++j)
            v->grad[j] += (out_raw->grad[j] - out_raw->nilai[j] * g_dot_out) / norma;
    };
    return out;
}

// Mask PADDING untuk attention. Keluaran (T, T): kolom >= panjang_isi diberi -inf,
// sisanya nol.
//
// KENAPA PERLU, DAN KENAPA BUKAN MASK KAUSAL
// ------------------------------------------
// Kueri dan kandidat panjangnya berbeda, jadi dipad sampai T. Tanpa mask ini, posisi
// padding ikut jadi KEY di attention -- token asli akan menyerap informasi dari posisi
// kosong, dan vektor kalimat hasil pooling jadi bergantung pada berapa banyak padding-nya.
// Itu bukan cuma tidak akurat: ia memberi jalan pintas "tebak dari panjang kalimat" yang
// akan terbaca seperti pemahaman makna.
//
// Mask KAUSAL sengaja TIDAK dipakai di sini. Vektor kalimat bukan pekerjaan autoregresif:
// tidak ada yang diramalkan, seluruh kalimat sudah tersedia. Membatasi tiap token hanya
// melihat ke belakang cuma membuang separuh konteks. Acuan PyTorch (`latih_semantik.py`,
// Trunk.pool) juga memanggil forward TANPA mask kausal -- keduanya harus sama supaya
// perbandingan trajektorinya sah.
//
// `multi_head_attention` di model.hpp memakai mask apa pun yang ukurannya cocok
// (baris 173: `if (panjang == baris(mask))`), jadi tidak ada perubahan yang diperlukan
// di sana.
inline TensorPtr buat_mask_pad(int T, int panjang_isi) {
    if (panjang_isi < 1) panjang_isi = 1;
    if (panjang_isi > T) panjang_isi = T;
    std::vector<double> m(static_cast<size_t>(T) * T, 0.0);
    const double NEG = -1e9;   // -inf sejati bikin softmax menghasilkan NaN saat SELURUH
                                // baris ter-mask; -1e9 memberi nol yang sama tanpa risiko itu
    for (int i = 0; i < T; ++i)
        for (int j = panjang_isi; j < T; ++j) m[static_cast<size_t>(i) * T + j] = NEG;
    return buat_tensor(T, T, m);
}

// ATTENTION POOLING: vektor kalimat = sum_t alpha_t * h_t, alpha = softmax_t(h_t . w),
// hanya atas `panjang` baris pertama (token asli, bukan padding). Keluaran (1, d).
//
// KENAPA ADA -- diukur, bukan gaya (24 Sep 2026)
// ----------------------------------------------
// Uji struktur (uji_struktur.py, 72 butir): SEMUA model lolos 5,6-15% (acak 50%) --
// mereka menilai kalimat berkata-sama-bermakna-beda LEBIH mirip daripada parafrase maknanya.
// Negasi paling parah: "suka" vs "tidak suka" kosinus 0,92, lawan parafrase 0,69.
// Mekanismenya bisa ditunjuk: rerata_bermask memberi bobot 1/n ke SETIAP token, jadi "tidak"
// di kalimat 5 kata menyumbang ~1/5. Kata yang paling menentukan makna paling tenggelam, dan
// semua tuas yang pernah dicoba (kapasitas, data, pretraining, pengecoh sulit) memakai
// pooling yang SAMA -- penjelasan paling masuk akal kenapa tak satu pun menggerakkan makna.
//
// Di sini model MEMPELAJARI token mana yang penting lewat satu vektor w (d parameter).
//
// w = 0 IDENTIK DENGAN rerata_bermask
// -----------------------------------
// Semua skor 0 -> alpha seragam 1/n -> keluaran = rerata. Jadi dengan w diinisialisasi nol,
// model mulai TEPAT dari pooling lama dan hanya menjauh bila itu menurunkan loss. Satu-satunya
// kebebasan baru = memberi bobot berbeda ke tiap kata. Itu yang membuat perbandingannya bersih.
// (Diverifikasi di gradcheck_pool.cpp.)
//
// Gradient: baris >= panjang tidak menerima apa pun (sama dengan rerata_bermask).
//   out_j        = sum_t a_t H[t,j]
//   dL/dH[t,j]  += a_t g_j                           (jalur langsung)
//   b_t          = sum_j g_j H[t,j]                   (dL/d a_t)
//   dL/ds_t      = a_t (b_t - sum_u a_u b_u)          (turunan softmax)
//   dL/dH[t,j]  += dL/ds_t * w_j                      (lewat skor)
//   dL/dw_j     += sum_t dL/ds_t * H[t,j]
inline TensorPtr pool_atensi(const TensorPtr& x, int panjang, const TensorPtr& w) {
    const int T = x->rows, d = x->cols;
    if (panjang < 1) panjang = 1;
    if (panjang > T) panjang = T;

    std::vector<double> a(panjang);
    double mx = -1e300;
    for (int t = 0; t < panjang; ++t) {
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += x->nilai[t * d + j] * w->nilai[j];
        a[t] = s;
        if (s > mx) mx = s;
    }
    double z = 0.0;
    for (int t = 0; t < panjang; ++t) { a[t] = std::exp(a[t] - mx); z += a[t]; }
    for (int t = 0; t < panjang; ++t) a[t] /= z;

    auto out = buat_tensor(1, d, std::vector<double>(d, 0.0));
    for (int t = 0; t < panjang; ++t)
        for (int j = 0; j < d; ++j) out->nilai[j] += a[t] * x->nilai[t * d + j];

    out->induk = {x, w};
    Tensor* out_raw = out.get();
    out->backward_lokal = [x, w, out_raw, panjang, d, a]() {
        const std::vector<double>& g = out_raw->grad;
        std::vector<double> b(panjang, 0.0);
        double ab = 0.0;
        for (int t = 0; t < panjang; ++t) {
            for (int j = 0; j < d; ++j) b[t] += g[j] * x->nilai[t * d + j];
            ab += a[t] * b[t];
        }
        for (int t = 0; t < panjang; ++t) {
            const double ds = a[t] * (b[t] - ab);
            for (int j = 0; j < d; ++j) {
                x->grad[t * d + j] += a[t] * g[j] + ds * w->nilai[j];
                w->grad[j] += ds * x->nilai[t * d + j];
            }
        }
    };
    return out;
}
