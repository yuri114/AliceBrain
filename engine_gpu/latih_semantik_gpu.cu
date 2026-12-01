// Training objektif CONTRASTIVE di GPU -- transformer di device, kepala semantik di host.
//
// KENAPA ADA
// ----------
// Port CPU (`latih_semantik.cpp`) sudah terverifikasi bagian demi bagian: gradient check
// 5/5, pembacaan data cocok patokan, penilaian terbukti benar (akurasi latih 53% -> 97%).
// Yang TIDAK bisa diselesaikan di CPU adalah verifikasi akhirnya. Di 2.000 blok kedua
// implementasi sama-sama overfitting berat, sehingga yang menentukan hasil bukan kebenaran
// port melainkan perbedaan regularisasi. Perbandingan yang sah butuh 200.000 blok, dan
// jalur CPU perlu BERHARI-HARI untuk itu (2.000 blok saja 20 menit).
//
// Jadi berkas ini bukan optimasi kecepatan -- ia PRASYARAT VERIFIKASI.
//
// RANCANGAN: transformer di GPU, kepala semantik di HOST
// ------------------------------------------------------
// Pooling dan normalisasi dikerjakan di CPU dalam double, bukan di kernel GPU, meski
// kernelnya sudah ditulis dan lolos uji 5/5 (`test_semantik_gpu.cu`). Alasannya bukan
// kemalasan:
//
//   * X_norm_akhir cuma 64 x 116 = 59 KB per urutan. Menariknya ke host, mengolah, dan
//     mengirim balik gradiennya memakan MIKRODETIK -- tidak terukur dibanding transformer.
//   * Bagian yang BARU (pool + normalisasi + skor + CE) karena itu tetap memakai
//     `engine/semantik_ops.hpp` yang SUDAH lolos gradient check lawan turunan numerik.
//     Memakai kernel GPU di sini berarti mengganti kode terverifikasi dengan kode yang
//     verifikasinya lebih lemah (satu pemanggilan, bukan turunan numerik), demi kecepatan
//     yang tidak terukur. Itu pertukaran yang salah.
//   * Kernel GPU-nya tetap ada dan tetap benar; ia baru berguna kalau SELURUH pipeline
//     dipindah ke device (full residency), bukan di jalur ini.
//
// RECOMPUTE, BUKAN 4 SALINAN BUFFER
// ---------------------------------
// GpuModel punya SATU set buffer aktivasi. Satu blok data butuh 4 urutan (1 kueri +
// 3 kandidat) yang semuanya harus selesai forward sebelum lossnya bisa dihitung. Dua
// pilihan: alokasi 4 set buffer, atau forward ulang saat backward. Dipilih recompute --
// biayanya 2x forward, tapi tidak menggandakan memori dan TIDAK menambah jalur kode baru
// yang bisa salah.
//
// PERINGATAN dX_last
// ------------------
// Backward batang WAJIB menolkan `dX_last` dan `X0.grad` tiap urutan. Kernel layernorm
// backward menulis ke situ dengan `+=`. Bug `dX_last` dulu persis ini: buffer tidak
// pernah dinolkan, gradient palsu menumpuk lintas langkah, loss mentok di ppl ~4000, dan
// 31/31 unit test kernel tetap lolos.
//
// Build : nvcc -O2 -std=c++17 engine_gpu/latih_semantik_gpu.cu -o latih_semantik_gpu.exe
// Pakai : ./latih_semantik_gpu.exe [--maks-blok N] [--epoch N] [--d N] [--nlayer N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../engine/model.hpp"
#include "../engine/semantik_ops.hpp"
#include "gpu_transformer.cuh"

struct Blok {
    std::vector<int> kueri;
    std::vector<std::vector<int>> kandidat;
    int label = 0;
};

static std::vector<Blok> muat_bin(const std::string& path, size_t maks) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Gak ada %s\n", path.c_str()); std::exit(1); }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "ALCOCOK1", 8) != 0) {
        std::fprintf(stderr, "Format salah: %s\n", path.c_str()); std::exit(1);
    }
    uint32_t n_blok = 0;
    f.read(reinterpret_cast<char*>(&n_blok), 4);
    auto baca_urut = [&]() {
        uint16_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 2);
        std::vector<int> t(n);
        for (uint16_t i = 0; i < n; ++i) {
            uint16_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 2);
            t[i] = v;
        }
        return t;
    };
    std::vector<Blok> out;
    for (uint32_t i = 0; i < n_blok; ++i) {
        uint8_t nk = 0, lb = 0;
        f.read(reinterpret_cast<char*>(&nk), 1);
        f.read(reinterpret_cast<char*>(&lb), 1);
        Blok b;
        b.label = lb;
        b.kueri = baca_urut();
        for (uint8_t j = 0; j < nk; ++j) b.kandidat.push_back(baca_urut());
        if (maks == 0 || out.size() < maks) out.push_back(std::move(b));
        else break;
    }
    return out;
}

// Patokan non-model, dihitung SEBELUM model dilatih. Sama persis dengan versi CPU --
// kalau angkanya berbeda, berarti kedua program membaca data yang berbeda.
static void patokan(const std::vector<Blok>& data, double* acak, double* tumpang) {
    double a = 0.0;
    int benar = 0;
    for (const auto& b : data) {
        a += 1.0 / std::max<size_t>(1, b.kandidat.size());
        std::vector<int> q = b.kueri;
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        int terbaik = -1, skor_terbaik = -1;
        for (size_t i = 0; i < b.kandidat.size(); ++i) {
            std::vector<int> k = b.kandidat[i];
            std::sort(k.begin(), k.end());
            k.erase(std::unique(k.begin(), k.end()), k.end());
            std::vector<int> irisan;
            std::set_intersection(q.begin(), q.end(), k.begin(), k.end(),
                                   std::back_inserter(irisan));
            if (static_cast<int>(irisan.size()) > skor_terbaik) {
                skor_terbaik = static_cast<int>(irisan.size());
                terbaik = static_cast<int>(i);
            }
        }
        if (terbaik == b.label) benar++;
    }
    *acak = 100.0 * a / data.size();
    *tumpang = 100.0 * benar / data.size();
}

// ---------------------------------------------------------------------------------
// Mask PADDING di device. Ditulis ulang tiap urutan karena panjang isinya berbeda-beda.
// Mask KAUSAL sengaja tidak dipakai -- vektor kalimat bukan pekerjaan autoregresif.
// ---------------------------------------------------------------------------------
static void pasang_mask_pad(GpuModel& m, int T, int isi) {
    static std::vector<float> h;
    h.assign(static_cast<size_t>(T) * T, 0.0f);
    for (int i = 0; i < T; ++i)
        for (int j = isi; j < T; ++j) h[static_cast<size_t>(i) * T + j] = -1e9f;
    CUDA_CHECK(cudaMemcpy(m.mask, h.data(), sizeof(float) * h.size(), cudaMemcpyHostToDevice));
}

// Forward BATANG saja: berhenti di X_norm_akhir, tanpa proyeksi keluaran dan tanpa CE.
// Urutan pemanggilannya sama persis dengan gpu_forward() sampai titik itu.
static void forward_batang_gpu(GpuModel& m, const std::vector<int>& tok, int isi) {
    int panjang = m.seq_len, d_model = m.d_model;
    std::vector<int> pad = tok;
    pad.resize(panjang, 0);
    pasang_mask_pad(m, panjang, isi);
    CUDA_CHECK(cudaMemcpy(m.d_token, pad.data(), sizeof(int) * panjang, cudaMemcpyHostToDevice));
    gpu_embed_forward_tied(m.emb_karakter.val, m.emb_posisi.val, m.d_token, m.X0.val,
                            panjang, d_model);
    const double* X_cur = m.X0.val;
    for (auto& blk : m.blocks) {
        forward_block(blk, X_cur, m.mask);
        X_cur = blk.X_out;
    }
    gpu_layernorm_forward_dd(X_cur, m.ln_akhir_g.val, m.ln_akhir_b.val, m.X_norm_akhir.val,
                              m.invstd_akhir, m.xhat_akhir, panjang, d_model);
}

// Backward BATANG saja: mulai dari X_norm_akhir.grad yang sudah diisi dari host.
// Gradient PARAMETER sengaja TIDAK dinolkan di sini -- ia menumpuk lintas urutan dan
// lintas blok dalam satu batch, dan dinolkan sekali per langkah optimizer.
static void backward_batang_gpu(GpuModel& m) {
    int panjang = m.seq_len, d_model = m.d_model;
    // Gradient AKTIVASI wajib dinolkan TIAP urutan -- lihat peringatan dX_last di kepala.
    gpu_zero_d(m.X0.grad, panjang * d_model);
    gpu_zero_d(m.dX_last, panjang * d_model);
    gpu_layernorm_backward_dd(m.X_norm_akhir.grad, m.ln_akhir_g.val, m.xhat_akhir,
                               m.invstd_akhir, m.dX_last, m.ln_akhir_g.grad,
                               m.ln_akhir_b.grad, panjang, d_model);
    int n_layer = static_cast<int>(m.blocks.size());
    for (int i = n_layer - 1; i >= 0; --i) {
        const double* X_in = (i == 0) ? m.X0.val : m.blocks[i - 1].X_out;
        const double* dXout = (i == n_layer - 1) ? m.dX_last : m.blocks[i + 1].dX_in;
        backward_block(m.blocks[i], X_in, dXout, m.blocks[i].dX_in, m.mask);
    }
    gpu_embed_backward_tied(m.blocks[0].dX_in, m.d_token, m.emb_karakter.grad,
                             m.emb_posisi.grad, panjang, d_model);
}

// Menarik X_norm_akhir ke host sebagai TensorPtr, supaya kepala semantiknya bisa dirakit
// dengan operasi CPU yang sudah lolos gradient check numerik.
static TensorPtr unduh_batang(GpuModel& m) {
    int T = m.seq_len, d = m.d_model;
    std::vector<double> h(static_cast<size_t>(T) * d);
    CUDA_CHECK(cudaMemcpy(h.data(), m.X_norm_akhir.val, sizeof(double) * h.size(),
                           cudaMemcpyDeviceToHost));
    return buat_tensor(T, d, std::move(h));
}

static void unggah_grad_batang(GpuModel& m, const TensorPtr& h) {
    CUDA_CHECK(cudaMemcpy(m.X_norm_akhir.grad, h->grad.data(),
                           sizeof(double) * h->grad.size(), cudaMemcpyHostToDevice));
}

// ---------------------------------------------------------------------------------
// CHECKPOINT -- ditambahkan sesudah run 3 jam hilang karena tidak ada.
//
// Berkas ini semula ditulis sebagai program verifikasi sekali-jalan, dan itu keliru:
// di laptop ini run berjam-jam SELALU terputus (baterai habis, pulang ke rumah, GPU
// direbut aplikasi lain). `train_gpu` menyimpan tiap 20.000 chunk justru karena
// pelajaran itu -- dan pelajaran itu tidak terbawa ke sini.
//
// Urutan penulisan SENGAJA: bobot dulu, baru state. Kalau proses mati di antara
// keduanya, state menunjuk titik yang bobotnya SUDAH tersimpan penuh -- tidak pernah
// sebaliknya. Pola ini disalin dari simpan_titik() di train_gpu.cu.
struct StateSemantik {
    int epoch = 1, blok_selesai = 0, langkah_t = 0;
    double loss_akum = 0.0;
    int n_akum = 0;
};

static void simpan_titik(GpuModel& m, ModelTransformer& cpu, const ModelConfig& cfg,
                          const StateSemantik& st, const std::string& dasar) {
    gpu_download_model_to_cpu(m, cpu);
    simpan_model(dasar + ".bin", cfg, cpu);
    std::vector<double> opt;
    gpu_unduh_state_optimizer(m, opt);
    std::ofstream f(dasar + "_state.bin", std::ios::binary);
    f.write("ALSEM001", 8);
    f.write(reinterpret_cast<const char*>(&st.epoch), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.blok_selesai), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.langkah_t), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.loss_akum), sizeof(double));
    f.write(reinterpret_cast<const char*>(&st.n_akum), sizeof(int));
    long long n_opt = static_cast<long long>(opt.size());
    f.write(reinterpret_cast<const char*>(&n_opt), sizeof(long long));
    if (n_opt) f.write(reinterpret_cast<const char*>(opt.data()), sizeof(double) * n_opt);
}

static bool muat_titik(GpuModel& m, ModelTransformer& cpu, ModelConfig& cfg,
                        StateSemantik& st, const std::string& dasar, std::mt19937& rng) {
    std::ifstream f(dasar + "_state.bin", std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "ALSEM001", 8) != 0) return false;
    if (!muat_model(dasar + ".bin", cfg, cpu, rng)) return false;
    f.read(reinterpret_cast<char*>(&st.epoch), sizeof(int));
    f.read(reinterpret_cast<char*>(&st.blok_selesai), sizeof(int));
    f.read(reinterpret_cast<char*>(&st.langkah_t), sizeof(int));
    f.read(reinterpret_cast<char*>(&st.loss_akum), sizeof(double));
    f.read(reinterpret_cast<char*>(&st.n_akum), sizeof(int));
    long long n_opt = 0;
    f.read(reinterpret_cast<char*>(&n_opt), sizeof(long long));
    std::vector<double> opt(static_cast<size_t>(n_opt));
    if (n_opt) f.read(reinterpret_cast<char*>(opt.data()), sizeof(double) * n_opt);
    if (!f) return false;
    gpu_upload_model_from_cpu(m, cpu);
    gpu_unggah_state_optimizer(m, opt);
    return true;
}

// ---------------------------------------------------------------------------------------
// ATTENTION POOLING -- parameter w (1 x d) hidup di HOST, di luar GpuModel (24 Sep 2026).
//
// Kepala semantik (pooling, normalisasi, kosinus, loss) memang sudah dihitung di host
// dengan autodiff engine; gradient per token lalu diunggah ke batang GPU. Jadi w cukup jadi
// tensor host biasa: backward() MENUMPUK gradient (tidak mengenolkan apa pun), sehingga
// gradient w terakumulasi sepanjang batch persis seperti gradient batang di GPU.
//
// Disimpan di berkas TERPISAH (<dasar>_pool.bin) karena format checkpoint model (dan
// seluruh alat yang membacanya) tidak boleh berubah. Isinya w + momen Adam, supaya resume
// melanjutkan optimizer w dengan benar, bukan memulainya ulang.
//
// Optimizer w: Adam, lr SAMA dengan batang, langkah SAMA (langkah_t), TANPA weight decay
// (w menentukan SEBERAPA TAJAM pemilihan token; menariknya ke nol berarti menarik kembali
// ke rata-rata -- itu keputusan eksperimen, bukan regularisasi). Norm gradient w diklip ke 1
// secara TERPISAH dari batang (klip batang ada di GPU dan tak melihat w).
struct PoolAtensi {
    TensorPtr w;
    std::vector<double> m1, m2;
};

static void simpan_pool(const std::string& path, const PoolAtensi& p) {
    std::ofstream f(path, std::ios::binary);
    f.write("ALPOOL01", 8);
    const int d = static_cast<int>(p.w->nilai.size());
    f.write(reinterpret_cast<const char*>(&d), sizeof(int));
    f.write(reinterpret_cast<const char*>(p.w->nilai.data()), sizeof(double) * d);
    f.write(reinterpret_cast<const char*>(p.m1.data()), sizeof(double) * d);
    f.write(reinterpret_cast<const char*>(p.m2.data()), sizeof(double) * d);
}

static bool muat_pool(const std::string& path, PoolAtensi& p) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    int d = 0;
    f.read(reinterpret_cast<char*>(&d), sizeof(int));
    if (std::memcmp(magic, "ALPOOL01", 8) != 0 || d != static_cast<int>(p.w->nilai.size())) {
        std::fprintf(stderr, "Berkas pool %s rusak atau d-nya beda\n", path.c_str());
        std::exit(1);
    }
    f.read(reinterpret_cast<char*>(p.w->nilai.data()), sizeof(double) * d);
    f.read(reinterpret_cast<char*>(p.m1.data()), sizeof(double) * d);
    f.read(reinterpret_cast<char*>(p.m2.data()), sizeof(double) * d);
    return static_cast<bool>(f);
}

static void langkah_pool(PoolAtensi& p, double lr, int t) {
    auto& g = p.w->grad;
    double nrm = 0.0;
    for (double x : g) nrm += x * x;
    nrm = std::sqrt(nrm);
    const double skala = nrm > 1.0 ? 1.0 / nrm : 1.0;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const double k1 = 1.0 - std::pow(b1, t), k2 = 1.0 - std::pow(b2, t);
    for (size_t j = 0; j < g.size(); ++j) {
        const double gj = g[j] * skala;
        p.m1[j] = b1 * p.m1[j] + (1 - b1) * gj;
        p.m2[j] = b2 * p.m2[j] + (1 - b2) * gj * gj;
        p.w->nilai[j] -= lr * (p.m1[j] / k1) / (std::sqrt(p.m2[j] / k2) + eps);
        g[j] = 0.0;
    }
}

int main(int argc, char** argv) {
    size_t maks_blok = 200000;
    // T=32, bukan 64: diukur, bukan ditebak. Median urutan di korpus `cocok` cuma 9
    // token dan persentil 99 cuma 23, sementara pad ke 64 membuang 85,2% posisi yang
    // dihitung (51,2 juta posisi untuk 7,57 juta token isi). Attention kuadratik, jadi
    // pemborosannya lebih besar lagi di bagian itu. HARUS sama dengan PANJANG di
    // latih_semantik.py -- kalau berbeda, kedua implementasi melihat masukan berbeda.
    int epoch = 6, d_model = 116, n_layer = 2, n_head = 4, T = 32, BATCH = 96;
    std::string path_train = "data/cocok_train.bin";
    std::string path_val = "data/cocok_val.bin";
    std::string path_init;             // lihat --init-dari
    double lr = 3e-4, suhu = 0.07, WD = 0.01;
    int simpan_tiap = 5000;            // blok; lihat --simpan-tiap
    bool pool_atensi_aktif = false;    // lihat --pool
    for (int i = 1; i < argc - 1; ++i) {
        std::string a = argv[i];
        if (a == "--maks-blok") maks_blok = std::stoull(argv[++i]);
        else if (a == "--epoch") epoch = std::stoi(argv[++i]);
        else if (a == "--d") d_model = std::stoi(argv[++i]);
        else if (a == "--nlayer") n_layer = std::stoi(argv[++i]);
        else if (a == "--lr") lr = std::stod(argv[++i]);
        // Path korpus latih jadi argumen untuk uji SKALA DATA. Berkas VALIDASI sengaja
        // tetap dipatri: kedua run harus dinilai di ujian yang SAMA PERSIS, kalau tidak
        // "lebih banyak data menolong" tidak bisa dibedakan dari "ujiannya kebetulan
        // lebih mudah". Membuatnya bisa diganti berarti membuka celah itu.
        else if (a == "--train") path_train = argv[++i];
        // --val dibuka 18 Sep 2026, TAPI bahaya yang ditulis di atas tetap berlaku. Ia ada
        // HANYA untuk eksperimen tertutup di korpus lain (XPersona), yang ujiannya memang
        // harus berbeda karena domainnya berbeda. DI DALAM satu seri perbandingan, berkas
        // validasi WAJIB sama untuk semua run -- kalau tidak, "korpus ini lebih baik" tidak
        // bisa dibedakan dari "ujiannya kebetulan lebih mudah". Path ujian karena itu ikut
        // DICETAK di kepala log, supaya tiap log menyatakan sendiri ujian mana yang dipakai.
        else if (a == "--val") path_val = argv[++i];
        // --init-dari: mulai dari BOBOT checkpoint pretraining, bukan dari acak.
        //
        // KENAPA BARU ADA SEKARANG (21 Sep 2026): proyek ini sudah lama punya pipeline
        // pretraining prediksi token (`train_gpu.exe`) -- seluruh garis kerja bpb memakainya
        // -- tapi checkpoint-checkpoint itu TIDAK PERNAH SEKALI PUN dipakai memulai tugas
        // semantik. Trainer ini selalu `buat_model(cfg, rng)` lalu memuat checkpoint
        // semantiknya sendiri. Dua garis kerja berjalan berdampingan tanpa pernah bertemu.
        //
        // Yang dimuat HANYA bobot; state optimizer TIDAK, karena Adam dari objektif
        // prediksi-token tidak berarti apa-apa untuk objektif contrastive.
        //
        // Checkpoint semantik yang sudah ada tetap MENANG -- melanjutkan run yang terputus
        // lebih penting daripada memulai ulang dari pretraining.
        else if (a == "--init-dari") path_init = argv[++i];
        // Interval simpan jadi argumen supaya uji lanjut-setelah-henti bisa berhenti di
        // titik yang PASTI tanpa menunggu 5.000 blok. Bawaannya tidak berubah.
        else if (a == "--simpan-tiap") simpan_tiap = std::stoi(argv[++i]);
        // --pool rerata|atensi. Bawaan rerata (semua run lama). Lihat PoolAtensi di atas.
        else if (a == "--pool") {
            std::string v = argv[++i];
            if (v == "atensi") pool_atensi_aktif = true;
            else if (v != "rerata") {
                std::fprintf(stderr, "--pool harus 'rerata' atau 'atensi', bukan '%s'\n", v.c_str());
                return 1;
            }
        }
    }
    for (int i = 1; i < argc; ++i) {
        // Saklar terpisah karena tidak punya nilai. INIT_FANIN mengubah inisialisasi
        // W_ff2 dari 2,15x terlalu besar jadi berskala fan-in -- lihat model.hpp.
        // Run dengan dan tanpa saklar ini TIDAK sebanding satu sama lain.
        if (std::string(argv[i]) == "--init-fanin") INIT_FANIN = true;
    }

    auto latih = muat_bin(path_train, maks_blok);
    auto val = muat_bin(path_val, 0);
    double p_acak = 0, p_tumpang = 0;
    patokan(val, &p_acak, &p_tumpang);

    std::printf("Data   : %zu blok latih, %zu blok validasi\n\n", latih.size(), val.size());
    std::printf("  korpus latih : %s\n", path_train.c_str());
    std::printf("  korpus UJIAN : %s\n", path_val.c_str());
    std::printf("PATOKAN NON-MODEL (dihitung SEBELUM model dilatih)\n");
    std::printf("  acak                       : %.1f%%\n", p_acak);
    std::printf("  tumpang-tindih token       : %.1f%%\n", p_tumpang);
    std::printf("  langit-langit korpus       : BELUM DIUKUR (bukan 100%%)\n");
    // Acuan sengaja TIDAK dicetak sebagai angka tetap lagi: 49,5% itu acuan PyTorch di
    // ujian SUBTITLE, dan mencetaknya di run XPersona akan mengundang perbandingan yang
    // tidak sah antar domain.
    std::printf("  (acuan hanya sah untuk ujian yang SAMA -- lihat korpus UJIAN di atas)\n\n");

    std::mt19937 rng(42);
    ModelConfig cfg{8000, n_layer, d_model, n_head, 4 * d_model, T};
    auto model_cpu = buat_model(cfg, rng);
    GpuModel m = buat_gpu_model(cfg);
    for (int l = 0; l < n_layer; ++l)
        m.blocks.push_back(buat_gpu_block(d_model, n_head, 4 * d_model, T));
    gpu_upload_model_from_cpu(m, model_cpu);

    // PRETRAINING: muat BOBOT saja, dengan pemeriksaan bentuk yang KETAT.
    //
    // Memuat bobot yang bentuknya tidak cocok akan menghasilkan sampah TANPA satu pun
    // galat -- model tetap jalan, lossnya tetap turun, dan tidak ada yang menunjukkan
    // penyebabnya. Karena itu tiap dimensi dibandingkan satu per satu, dan ketidakcocokan
    // menghentikan program, bukan sekadar memperingatkan.
    bool dari_pretrain = false;
    if (!path_init.empty()) {
        ModelConfig c2{};
        if (!muat_model(path_init, c2, model_cpu, rng)) {
            std::fprintf(stderr, "Gagal memuat bobot pretraining: %s\n", path_init.c_str());
            return 1;
        }
        if (c2.vocab_size != cfg.vocab_size || c2.n_layer != cfg.n_layer ||
            c2.d_model != cfg.d_model || c2.n_head != cfg.n_head ||
            c2.d_ff != cfg.d_ff) {
            std::fprintf(stderr,
                "Bentuk TIDAK COCOK.\n"
                "  pretraining : vocab=%d n_layer=%d d=%d head=%d ff=%d seq=%d\n"
                "  diminta     : vocab=%d n_layer=%d d=%d head=%d ff=%d seq=%d\n",
                c2.vocab_size, c2.n_layer, c2.d_model, c2.n_head, c2.d_ff, c2.seq_len,
                cfg.vocab_size, cfg.n_layer, cfg.d_model, cfg.n_head, cfg.d_ff, cfg.seq_len);
            return 1;
        }
        // seq_len SENGAJA tidak ikut disamakan di atas.
        //
        // Pretraining terukur lebih baik DAN lebih cepat di T=64 (ppl 23,9 -> 22,3;
        // 1994 -> 1028 detik), sementara tugas semantik sengaja memakai T=32 karena
        // urutannya pendek dan pad ke 64 membuang 85,2% posisi yang dihitung. Jadi kedua
        // tahap memang PANTAS punya T berbeda, dan menolak mentah-mentah cuma memaksa
        // salah satunya memakai angka yang buruk untuknya.
        //
        // Memotong itu sah karena embedding posisi diindeks per posisi: baris ke-t di
        // model T=64 adalah posisi t yang sama persis dengan baris ke-t di model T=32.
        // Baris 0..31 sudah dilatih sebagai posisi 0..31; membuang baris 32..63 tidak
        // mengubah arti baris yang tersisa.
        //
        // Arah sebaliknya TIDAK sah dan ditolak: kalau batang lebih PENDEK, posisi yang
        // kurang harus diisi entah dari mana, dan mengisinya acak membuat sebagian
        // urutan dikodekan dengan posisi yang tidak pernah dilatih -- rusaknya halus dan
        // akan terbaca seperti "model kurang pintar", bukan seperti bug.
        if (c2.seq_len < cfg.seq_len) {
            std::fprintf(stderr,
                "seq_len pretraining (%d) LEBIH PENDEK dari yang diminta (%d).\n"
                "  Posisi %d..%d tidak pernah dilatih; tidak ada cara sah mengisinya.\n",
                c2.seq_len, cfg.seq_len, c2.seq_len, cfg.seq_len - 1);
            return 1;
        }
        if (c2.seq_len > cfg.seq_len) {
            const size_t n = static_cast<size_t>(cfg.seq_len) * cfg.d_model;
            std::vector<double> potong(model_cpu.emb_posisi->nilai.begin(),
                                       model_cpu.emb_posisi->nilai.begin() + n);
            model_cpu.emb_posisi = buat_tensor(cfg.seq_len, cfg.d_model, std::move(potong));
            std::printf("  emb_posisi DIPOTONG: %d -> %d baris (posisi 0..%d dipakai apa adanya)\n",
                        c2.seq_len, cfg.seq_len, cfg.seq_len - 1);
        }
        gpu_upload_model_from_cpu(m, model_cpu);
        dari_pretrain = true;
    }

    const std::string DASAR = "checkpoints/model_semantik_gpu";
    const int SIMPAN_TIAP = simpan_tiap;   // blok, lihat --simpan-tiap
    StateSemantik st;
    if (muat_titik(m, model_cpu, cfg, st, DASAR, rng)) {
        std::printf("MELANJUTKAN dari epoch %d, blok %d (langkah optimizer %d)\n",
                    st.epoch, st.blok_selesai, st.langkah_t);
        if (dari_pretrain)
            std::printf("  (checkpoint semantik MENANG -- bobot pretraining diabaikan)\n");
        std::printf("\n");
    } else if (dari_pretrain) {
        std::printf("MULAI DARI PRETRAINING: %s\n", path_init.c_str());
        std::printf("  bobot batang dimuat; state optimizer TIDAK (objektifnya berbeda)\n\n");
    }

    size_t n_par = 0;
    for (auto& p : daftar_parameter(model_cpu)) n_par += p->nilai.size();
    std::printf("Model  : %zu parameter, d=%d, n_layer=%d, lr=%g, batch=%d, epoch=%d\n\n",
                n_par, d_model, n_layer, lr, BATCH, epoch);
    std::printf("  init   : %s\n\n", INIT_FANIN ? "BERSKALA FAN-IN" : "tetap 0,1 (bawaan)");

    // Pooling. w dimulai NOL -> identik persis dengan rerata (terverifikasi di
    // engine/gradcheck_pool.cpp), jadi run atensi mulai TEPAT dari titik run rerata.
    PoolAtensi pool;
    pool.w = buat_tensor(1, d_model, std::vector<double>(d_model, 0.0));
    pool.m1.assign(d_model, 0.0);
    pool.m2.assign(d_model, 0.0);
    const std::string PATH_POOL = DASAR + "_pool.bin";
    {
        std::ifstream ada(PATH_POOL, std::ios::binary);
        const bool ada_berkas = static_cast<bool>(ada);
        const bool melanjutkan = st.langkah_t > 0;
        // Ketidakcocokan antara checkpoint dan flag DIHENTIKAN, bukan diperingatkan:
        // melanjutkan run atensi sebagai rerata (atau sebaliknya) akan menghasilkan angka
        // yang terlihat wajar dari model yang tidak pernah dilatih seperti itu.
        if (melanjutkan && ada_berkas && !pool_atensi_aktif) {
            std::fprintf(stderr, "Checkpoint ini dilatih dengan --pool atensi (%s ada). "
                                 "Jalankan ulang dengan --pool atensi.\n", PATH_POOL.c_str());
            return 1;
        }
        if (melanjutkan && !ada_berkas && pool_atensi_aktif) {
            std::fprintf(stderr, "--pool atensi, tapi checkpoint yang dilanjutkan tidak punya %s "
                                 "(dilatih dengan rerata).\n", PATH_POOL.c_str());
            return 1;
        }
        if (!melanjutkan && ada_berkas) {
            std::fprintf(stderr, "Run BARU, tapi %s sisa run lama masih ada -- w basi akan "
                                 "termuat atau tertinggal. Hapus dulu.\n", PATH_POOL.c_str());
            return 1;
        }
        if (pool_atensi_aktif && ada_berkas && melanjutkan) {
            ada.close();
            muat_pool(PATH_POOL, pool);
        }
    }
    auto rangkum = [&](const TensorPtr& h, int isi) {
        return pool_atensi_aktif ? pool_atensi(h, isi, pool.w) : rerata_bermask(h, isi);
    };
    std::printf("  pooling: %s\n\n", pool_atensi_aktif
        ? "ATENSI (w dipelajari; w=0 identik rerata)" : "rerata (bawaan)");

    // Merakit kepala semantik di host dan mengembalikan (loss, benar?).
    // `simpan_grad` menentukan apakah backward dijalankan -- saat menilai, tidak.
    auto proses_blok = [&](const Blok& b, bool latih_mode, double skala_loss,
                            double* loss_out) {
        const int K = static_cast<int>(b.kandidat.size());
        std::vector<TensorPtr> h_semua;      // batang tiap urutan, di host
        std::vector<int> isi_semua;
        std::vector<const std::vector<int>*> tok_semua;
        tok_semua.push_back(&b.kueri);
        for (const auto& k : b.kandidat) tok_semua.push_back(&k);

        for (auto* tok : tok_semua) {
            int isi = static_cast<int>(std::min<size_t>(tok->size(), static_cast<size_t>(T)));
            if (isi < 1) isi = 1;
            forward_batang_gpu(m, *tok, isi);
            h_semua.push_back(unduh_batang(m));
            isi_semua.push_back(isi);
        }

        auto q = normalisasi_l2(rangkum(h_semua[0], isi_semua[0]));
        std::vector<TensorPtr> vk;
        for (int i = 0; i < K; ++i)
            vk.push_back(normalisasi_l2(rangkum(h_semua[i + 1], isi_semua[i + 1])));
        auto mat = gabung_baris(vk);
        auto skor = kali_skalar(matmul(q, transpos(mat)), 1.0 / suhu);
        auto loss_blok = cross_entropy_baris(skor, {b.label});
        *loss_out = loss_blok->nilai[0];

        int terbaik = 0;
        for (int i = 1; i < K; ++i)
            if (skor->nilai[i] > skor->nilai[terbaik]) terbaik = i;
        bool benar = (terbaik == b.label);
        if (!latih_mode) return benar;

        auto loss = kali_skalar(loss_blok, skala_loss);
        backward(loss);

        // Recompute: forward ulang tiap urutan supaya aktivasinya cocok, lalu backward.
        for (size_t i = 0; i < tok_semua.size(); ++i) {
            forward_batang_gpu(m, *tok_semua[i], isi_semua[i]);
            unggah_grad_batang(m, h_semua[i]);
            backward_batang_gpu(m);
        }
        return benar;
    };

    auto nilai_pada = [&](const std::vector<Blok>& data, size_t maks) {
        int benar = 0, n = 0;
        double buang = 0.0;
        for (const auto& b : data) {
            if (maks && static_cast<size_t>(n) >= maks) break;
            n++;
            if (proses_blok(b, false, 1.0, &buang)) benar++;
        }
        return 100.0 * benar / std::max(1, n);
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> urutan(latih.size());
    for (size_t i = 0; i < urutan.size(); ++i) urutan[i] = static_cast<int>(i);
    // BUG 24 Sep 2026 -- dulu `int langkah_t = 0;`. st.langkah_t DIMUAT oleh muat_titik()
    // dan DICETAK di log ("langkah optimizer N"), tapi tak pernah dipakai: tiap resume
    // memulai penghitung Adam dari 0 lagi. Momen m & v dipulihkan penuh, jadi koreksi bias
    // 1/(1-b^t) dihitung di t kecil untuk momen yang sudah matang -> langkah efektif
    // ~0,15-0,3x selama ~2.000-3.000 langkah sesudah tiap resume (1-2 epoch laju belajar
    // terpangkas diam-diam). Ketahuan lewat uji jeda-lawan-utuh DI BATAS EPOCH: epoch 2
    // loss 0,9224 (jeda) lawan 0,9460 (utuh, dua kali, konsisten). Uji jeda 17 Sep hanya
    // menjeda di tengah epoch dan tidak menangkap ini.
    int langkah_t = st.langkah_t;

    for (int ep = st.epoch; ep <= epoch; ++ep) {
        // URUTAN ACAK WAJIB REPRODUSIBEL, dan RNG-nya SENDIRI.
        //
        // Versi lama memakai `rng` utama. Itu salah: saat MELANJUTKAN, muat_titik() ->
        // muat_model() ikut memakai `rng`, sedangkan saat mulai baru tidak. Jadi state
        // RNG di titik shuffle BERBEDA antara kedua jalur, dan urutan blok yang dihasilkan
        // pun berbeda -- membuat "lewati blok yang sudah dikerjakan" melewati blok yang
        // SALAH. Di-seed dari nomor epoch, urutannya jadi fungsi murni dari (ukuran
        // korpus, epoch) dan identik di jalur mana pun.
        for (size_t i = 0; i < urutan.size(); ++i) urutan[i] = static_cast<int>(i);
        std::mt19937 rng_urutan(4242 + ep);
        std::shuffle(urutan.begin(), urutan.end(), rng_urutan);
        gpu_zero_all_grad(m);
        int dalam_batch = 0, n = 0;
        double total = 0.0;
        // Melanjutkan di TENGAH epoch: lewati blok yang sudah dikerjakan.
        //
        // BUG 17 Sep 2026 -- `posisi` ini dulu tidak ada, dan syaratnya `n < lewati`.
        // `blok_selesai` dan `n_akum` disimpan dengan nilai yang SAMA, jadi sesudah
        // `n = st.n_akum` syarat itu langsung salah dan TIDAK ADA satu blok pun yang
        // dilewati: seluruh korpus diulang dari posisi nol sementara `n` terus naik.
        // Gejalanya "2250000/1999996" di log -- blok diproses melebihi isi korpus.
        // Run 12 jam hilang karena ini. `n` dipakai untuk rata-rata loss dan progres,
        // jadi ia TIDAK BOLEH merangkap penghitung posisi.
        int lewati = (ep == st.epoch) ? st.blok_selesai : 0;
        if (lewati) { total = st.loss_akum; n = st.n_akum; }
        double t_interval = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        int n_interval = n;
        int posisi = 0;
        int n_simpan = n;              // blok saat checkpoint terakhir; lihat di bawah
        for (int idx : urutan) {
            if (posisi++ < lewati) continue;
            double l = 0.0;
            proses_blok(latih[idx], true, 1.0 / BATCH, &l);
            total += l;
            n++;
            if (++dalam_batch == BATCH) {
                gpu_clip_grad_norm(m, 1.0);
                gpu_adam_step_model(m, lr, ++langkah_t, WD);
                gpu_zero_all_grad(m);
                if (pool_atensi_aktif) langkah_pool(pool, lr, langkah_t);
                dalam_batch = 0;
            }
            // SIMPAN HANYA DI BATAS BATCH.
            //
            // Gradient menumpuk lintas blok dalam satu batch dan baru dipakai saat batch
            // penuh. Kalau checkpoint jatuh di TENGAH batch, gradient blok-blok yang sudah
            // diproses tapi belum di-step ikut hilang saat run dihentikan -- diukur 17 Sep
            // 2026: berhenti di blok 7.000 membuang 88 blok (7000 - 72x96), dan trajektori
            // "dilanjutkan" menyimpang 0,0004 dari "tanpa henti". Kecil, tapi berarti hasil
            // run yang dijeda TIDAK sama dengan yang tidak dijeda, dan itu tidak boleh
            // dibiarkan di run 11 jam yang pasti akan dijeda beberapa kali.
            if (dalam_batch == 0 && n - n_simpan >= SIMPAN_TIAP) {
                n_simpan = n;
                double sekarang = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count();
                // LAJU PER INTERVAL, bukan rata-rata sejak awal. Run sebelumnya melambat
                // 13x di tengah jalan (GPU direbut aplikasi lain) dan itu baru ketahuan
                // setelah tiga jam, karena yang tercetak cuma waktu kumulatif.
                double laju = (n - n_interval) / std::max(1e-9, sekarang - t_interval);
                std::printf("    ep%d %d/%zu  loss %.4f  %.0f dtk  %.1f blok/dtk\n",
                            ep, n, latih.size(), total / std::max(1, n), sekarang, laju);
                std::fflush(stdout);
                t_interval = sekarang; n_interval = n;
                st.epoch = ep; st.blok_selesai = n; st.langkah_t = langkah_t;
                st.loss_akum = total; st.n_akum = n;
                simpan_titik(m, model_cpu, cfg, st, DASAR);
                if (pool_atensi_aktif) simpan_pool(PATH_POOL, pool);
            }
        }
        if (dalam_batch > 0) {
            gpu_clip_grad_norm(m, 1.0);
            gpu_adam_step_model(m, lr, ++langkah_t, WD);
            gpu_zero_all_grad(m);
            if (pool_atensi_aktif) langkah_pool(pool, lr, langkah_t);
        }
        st.epoch = ep + 1; st.blok_selesai = 0; st.loss_akum = 0.0; st.n_akum = 0;
        st.langkah_t = langkah_t;
        simpan_titik(m, model_cpu, cfg, st, DASAR);
                if (pool_atensi_aktif) simpan_pool(PATH_POOL, pool);

        // ARSIP PER-EPOCH -- checkpoint resume (DASAR) DITIMPA terus, jadi begitu training
        // selesai yang tersisa cuma epoch terakhir.
        //
        // Itu sudah menggigit TIGA KALI. Yang terakhir: batang ppl 17,4 memuncak 62,7% di
        // epoch 3 lalu turun ke 60,4% di epoch 6, dan model 62,7% itu tidak bisa diuji
        // lagi karena bobotnya sudah tertimpa. Satu run 6,5 jam, puncaknya hilang.
        //
        // Cukup BOBOTNYA saja: nilai_semantik_gpu hanya membaca <dasar>.bin, state
        // optimizer tidak dipakai menilai. 10 MB per epoch, bukan 30 MB.
        //
        // model_cpu sudah disinkronkan dari GPU oleh simpan_titik di atas, jadi tidak
        // perlu mengunduh ulang.
        simpan_model(DASAR + "_ep" + std::to_string(ep) + ".bin", cfg, model_cpu);
        // Arsip w ikut per epoch: tanpa ini, arsip epoch run atensi akan dinilai ulang oleh
        // nilai_semantik_gpu dengan pooling RERATA -- angka wajar dari model yang salah.
        if (pool_atensi_aktif)
            simpan_pool(DASAR + "_ep" + std::to_string(ep) + "_pool.bin", pool);

        std::printf("      [diagnostik] akurasi DATA LATIH (300 blok): %.1f%%\n",
                    nilai_pada(latih, 300));
        std::printf("  epoch %d -> loss %.4f | AKURASI VALIDASI %.1f%% | %.0f detik\n",
                    ep, total / n, nilai_pada(val, 0),
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }

    std::printf("\nRINGKAS\n");
    std::printf("  akurasi model          : %.1f%%\n", nilai_pada(val, 0));
    std::printf("  patokan acak           : %.1f%%\n", p_acak);
    std::printf("  patokan tumpang-tindih : %.1f%%\n", p_tumpang);
    return 0;
}
