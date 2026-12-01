// CROSS-ENCODER: kueri dan kandidat di-forward BERSAMA, bukan terpisah.
//
// KENAPA ADA
// ----------
// Bi-encoder (`latih_semantik_gpu.cu`) MENTOK di 58,3% dan tiga tuas besar semuanya
// memberi nol di ujian bersih XPersona:
//
//     waktu latihan   habis     (dataran sejak epoch 3, akurasi latih terus naik ke 87%)
//     data 1,48x      +0,4 poin (dalam derau)
//     kapasitas 2,5x  -0,1 poin (berpasangan 513 lawan 515, p=0,975)
//
// Yang menunjuk ke penyebabnya bukan angka-angka itu, melainkan pemilahan per-soal:
//
//     akurasi model di soal yang patokan HITUNG-KATA benar : 64,5%
//     akurasi model di soal yang patokan hitung-kata SALAH : 51,7%
//
// Baris kedua jauh di atas 33,3%, jadi model MEMANG menangkap makna di luar kata. Tapi
// baris pertama cuma 64,5% -- model gagal di 621 soal yang diselesaikan benar oleh
// penghitung kata lima baris. Ia membuang sinyal yang paling mudah.
//
// Tersangkanya rerata bermask: kueri dan tiap kandidat diratakan jadi SATU vektor
// masing-masing sebelum dibandingkan. Tumpang-tindih kata persis adalah justru jenis
// informasi yang paling hancur oleh perataan, dan ruang yang lebih besar (d=232) tidak
// memperbaikinya karena perataannya terjadi SESUDAH itu.
//
// APA YANG BERUBAH
// ----------------
//     bi-encoder  : forward(kueri) -> rerata -> L2 -> vektor
//                   forward(kandidat) -> rerata -> L2 -> vektor
//                   skor = cosine(keduanya) / suhu
//
//     cross-encoder: forward([kueri, PEMISAH, kandidat]) di T=64
//                    -> rerata -> linear(d->1) -> skor skalar
//
// Intinya: attention sudah mempertemukan token kueri dengan token kandidat SEBELUM apa
// pun diratakan. Perataan tetap ada, tapi ia meratakan sesuatu yang SUDAH membandingkan.
//
// KENAPA UJI INI BERSIH
// ---------------------
// Jumlah parameternya praktis SAMA (~1,269 juta lawan 1,265 juta): tambahannya cuma
// embedding posisi untuk T=64 (+3.712) dan kepala skor d->1 (+117), kurang dari 0,3%.
// Korpus, ujian, tokenizer, lr, batch, dan inisialisasi identik. Kalau angkanya bergerak,
// itu TIDAK bisa dikreditkan ke kapasitas.
//
// PEMISAH = TOKEN ID 1
// --------------------
// Diperiksa, bukan ditebak: dari 8.000 id di `vocab_cerita`, 6.356 dipakai korpus dan
// 1.644 bebas. Id 0 bebas TAPI dipakai sebagai PADDING di forward -- memakainya sebagai
// pemisah berarti satu embedding melayani dua makna. Dipakai id 1.
//
// KODE BARU SESEDIKIT MUNGKIN
// ---------------------------
// Operasi yang dipakai sudah lolos gradient check: `rerata_bermask`, `matmul`,
// `gabung_baris`, `transpos`, `cross_entropy_baris`, `adam_step`. Yang benar-benar baru
// cuma SATU parameter host (W_skor, d x 1) dan satu matmul. Gradient check-nya dijalankan
// ulang lewat `engine/gradcheck_cross.cpp`.
//
// Build : nvcc -O2 -std=c++17 engine_gpu/latih_cross_gpu.cu -o latih_cross_gpu.exe
// Pakai : ./latih_cross_gpu.exe --train X.bin --val Y.bin [--maks-blok N] [--epoch N]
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

// Token PEMISAH antara kueri dan kandidat. Id 1 dipilih karena diperiksa BEBAS di
// vocab_cerita (6.356 dari 8.000 id dipakai korpus), dan bukan id 0 yang sudah dipakai
// sebagai padding di forward.
static const int PEMISAH = 1;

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

// Checkpoint cross-encoder memakai magic SENDIRI (ALCRS001), bukan ALSEM001.
// Alasannya bukan kerapian: bentuk berkasnya berbeda (ada W_skor + state Adam-nya), dan
// kalau magic-nya sama, checkpoint bi-encoder akan termuat SEBAGIAN tanpa satu pun galat
// -- bobot batangnya masuk, kepala skornya diam-diam tetap acak. Itu jenis kegagalan yang
// tidak terlihat sampai berjam-jam kemudian, persis seperti bug `lewat-blok` 17 Sep.
static void simpan_titik(GpuModel& m, ModelTransformer& cpu, const ModelConfig& cfg,
                          const StateSemantik& st, const std::string& dasar,
                          const std::vector<TensorPtr>& Wkep,
                          const std::vector<const AdamState*>& Skep) {
    gpu_download_model_to_cpu(m, cpu);
    simpan_model(dasar + ".bin", cfg, cpu);
    std::vector<double> opt;
    gpu_unduh_state_optimizer(m, opt);
    std::ofstream f(dasar + "_state.bin", std::ios::binary);
    f.write("ALCRS001", 8);
    f.write(reinterpret_cast<const char*>(&st.epoch), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.blok_selesai), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.langkah_t), sizeof(int));
    f.write(reinterpret_cast<const char*>(&st.loss_akum), sizeof(double));
    f.write(reinterpret_cast<const char*>(&st.n_akum), sizeof(int));
    long long n_opt = static_cast<long long>(opt.size());
    f.write(reinterpret_cast<const char*>(&n_opt), sizeof(long long));
    if (n_opt) f.write(reinterpret_cast<const char*>(opt.data()), sizeof(double) * n_opt);
    // KEPALA SKOR + state Adam-nya. Tanpa ini, melanjutkan run akan memulihkan batangnya
    // tapi mengembalikan kepala skor ke acak -- model akan terlihat "melanjutkan" dengan
    // loss yang melompat, dan sebabnya tidak akan terbaca dari log.
    for (size_t k = 0; k < Wkep.size(); ++k) {
        long long n_w = static_cast<long long>(Wkep[k]->nilai.size());
        f.write(reinterpret_cast<const char*>(&n_w), sizeof(long long));
        f.write(reinterpret_cast<const char*>(Wkep[k]->nilai.data()), sizeof(double) * n_w);
        long long n_m = static_cast<long long>(Skep[k]->m.size());
        f.write(reinterpret_cast<const char*>(&n_m), sizeof(long long));
        if (n_m) {
            f.write(reinterpret_cast<const char*>(Skep[k]->m.data()), sizeof(double) * n_m);
            f.write(reinterpret_cast<const char*>(Skep[k]->v.data()), sizeof(double) * n_m);
        }
    }
}

static bool muat_titik(GpuModel& m, ModelTransformer& cpu, ModelConfig& cfg,
                        StateSemantik& st, const std::string& dasar, std::mt19937& rng,
                        std::vector<TensorPtr>& Wkep,
                        std::vector<AdamState*>& Skep) {
    std::ifstream f(dasar + "_state.bin", std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "ALCRS001", 8) != 0) return false;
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
    for (size_t k = 0; k < Wkep.size(); ++k) {
        long long n_w = 0;
        f.read(reinterpret_cast<char*>(&n_w), sizeof(long long));
        if (n_w != static_cast<long long>(Wkep[k]->nilai.size())) return false;
        f.read(reinterpret_cast<char*>(Wkep[k]->nilai.data()), sizeof(double) * n_w);
        long long n_m = 0;
        f.read(reinterpret_cast<char*>(&n_m), sizeof(long long));
        if (n_m) {
            Skep[k]->m.assign(static_cast<size_t>(n_m), 0.0);
            Skep[k]->v.assign(static_cast<size_t>(n_m), 0.0);
            f.read(reinterpret_cast<char*>(Skep[k]->m.data()), sizeof(double) * n_m);
            f.read(reinterpret_cast<char*>(Skep[k]->v.data()), sizeof(double) * n_m);
        }
    }
    if (!f) return false;
    gpu_upload_model_from_cpu(m, cpu);
    gpu_unggah_state_optimizer(m, opt);
    return true;
}

int main(int argc, char** argv) {
    size_t maks_blok = 200000;
    // T=32, bukan 64: diukur, bukan ditebak. Median urutan di korpus `cocok` cuma 9
    // token dan persentil 99 cuma 23, sementara pad ke 64 membuang 85,2% posisi yang
    // dihitung (51,2 juta posisi untuk 7,57 juta token isi). Attention kuadratik, jadi
    // pemborosannya lebih besar lagi di bagian itu. HARUS sama dengan PANJANG di
    // latih_semantik.py -- kalau berbeda, kedua implementasi melihat masukan berbeda.
    // T=64, bukan 32: satu urutan sekarang memuat kueri DAN kandidat sekaligus.
    // Median urutan tunggal 14 token, p99 29 -- jadi kueri+pemisah+kandidat hampir selalu
    // muat di 64. Yang melebihi dipotong di sisi KANDIDAT, kueri dipertahankan utuh.
    int epoch = 6, d_model = 116, n_layer = 2, n_head = 4, T = 64, BATCH = 96;
    std::string path_train = "data/cocok_train.bin";
    std::string path_val = "data/cocok_val.bin";
    double lr = 3e-4, suhu = 0.07, WD = 0.01;
    int simpan_tiap = 5000;            // blok; lihat --simpan-tiap
    double skala_logit = 1.0;          // lihat --skala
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
        // SKALA LOGIT -- ditambahkan sesudah probe 20 Sep 2026 menunjukkan cross-encoder
        // belajar ~5x lebih lambat per langkah daripada bi-encoder (loss 1,0896 setelah
        // 525 langkah, lawan 1,0914 setelah 106 langkah).
        //
        // Sebabnya bisa dihitung, bukan ditebak: `rerata_bermask` merata-ratakan ~15
        // posisi, sehingga norma vektornya mengecil sekitar sqrt(15). Dengan inisialisasi
        // fan-in, logit keluar dengan simpangan ~0,26 -- softmax tiga arah jadi nyaris
        // seragam dan gradiennya tipis. Bi-encoder tidak kena ini karena cosine-nya
        // dikalikan 1/suhu = 14,3.
        //
        // Kepala linear TIDAK terbatas seperti cosine, jadi W_skor bisa tumbuh sendiri --
        // tapi lambat, dan "lambat" di run 8 jam terbaca sebagai "tidak bekerja".
        else if (a == "--skala") skala_logit = std::stod(argv[++i]);
        // Interval simpan jadi argumen supaya uji lanjut-setelah-henti bisa berhenti di
        // titik yang PASTI tanpa menunggu 5.000 blok. Bawaannya tidak berubah.
        else if (a == "--simpan-tiap") simpan_tiap = std::stoi(argv[++i]);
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

    // KEPALA SKOR: MLP dua lapis (d -> d -> 1), BUKAN linear tunggal.
    //
    // KENAPA BUKAN LINEAR -- ini diukur, bukan gaya:
    // Dengan skor = pooled . W, turunannya terhadap `pooled` adalah W ITU SENDIRI --
    // vektor yang sama untuk setiap contoh, setiap kandidat, setiap langkah. Seluruh
    // transformer karena itu cuma menerima sinyal belajar di SATU arah dalam ruang
    // d-dimensi. Diverifikasi numerik 21 Sep 2026:
    //
    //     kosinus arah gradient ke batang, antar contoh BERBEDA:
    //       bi-encoder    : +0,32 dan +0,34   (berubah tiap contoh)
    //       kepala linear : +1,0000           (SELALU sama -- bottleneck rank-1)
    //
    // Akibatnya terlihat di trajektori: dalam 50.400 blok, bi-encoder menurunkan loss
    // 0,0453 sementara cross-encoder berkepala linear cuma 0,0108, dan jaraknya MELEBAR.
    //
    // Cross-encoder sungguhan tidak kena ini karena batangnya sudah DILATIH LEBIH DULU --
    // kepala linear di sana cuma menyetel representasi yang sudah bagus. Melatih dari nol
    // lewat kepala rank-1 adalah hal yang berbeda.
    //
    // Dengan MLP, turunannya jadi W1^T . diag(relu') . w2, dan `relu'` bergantung pada
    // MASUKAN -- jadi arah gradiennya berubah tiap contoh. Ongkosnya ~1% parameter, dan
    // `matmul` serta `relu_tensor` dua-duanya sudah terverifikasi.
    std::mt19937 rng_skor(1234);
    std::normal_distribution<double> n01(0.0, 1.0);
    auto par_acak = [&](int r, int c) {
        std::vector<double> v(static_cast<size_t>(r) * c);
        double s = 1.0 / std::sqrt(static_cast<double>(r));   // berskala fan-in
        for (auto& x : v) x = n01(rng_skor) * s;
        return buat_tensor(r, c, std::move(v));
    };
    TensorPtr W1_skor = par_acak(d_model, d_model);
    TensorPtr W2_skor = par_acak(d_model, 1);
    AdamState st_W1, st_W2;

    const std::string DASAR = "checkpoints/model_semantik_gpu";
    const int SIMPAN_TIAP = simpan_tiap;   // blok, lihat --simpan-tiap
    StateSemantik st;
    std::vector<TensorPtr> Wkep{W1_skor, W2_skor};
    std::vector<AdamState*> Skep{&st_W1, &st_W2};
    if (muat_titik(m, model_cpu, cfg, st, DASAR, rng, Wkep, Skep))
        std::printf("MELANJUTKAN dari epoch %d, blok %d (langkah optimizer %d)\n\n",
                    st.epoch, st.blok_selesai, st.langkah_t);

    size_t n_par = 0;
    for (auto& p : daftar_parameter(model_cpu)) n_par += p->nilai.size();
    std::printf("Model  : %zu parameter (termasuk kepala skor %d), d=%d, n_layer=%d, "
                "lr=%g, batch=%d, epoch=%d\n\n",
                n_par + static_cast<size_t>(d_model) * d_model + d_model,
                d_model * d_model + d_model, d_model, n_layer,
                lr, BATCH, epoch);

    std::printf("  init   : %s\n", INIT_FANIN ? "BERSKALA FAN-IN" : "tetap 0,1 (bawaan)");
    std::printf("  kepala : cross-encoder, T=%d, pemisah id %d, +%d parameter, "
                "skala logit %g\n\n", T, PEMISAH, d_model, skala_logit);

    // Merakit kepala semantik di host dan mengembalikan (loss, benar?).
    // `simpan_grad` menentukan apakah backward dijalankan -- saat menilai, tidak.
    // Merakit SATU urutan gabungan per kandidat, lalu menilainya.
    //
    // Bi-encoder mem-forward 4 urutan per blok (kueri + 3 kandidat) dan membandingkan
    // vektornya. Di sini 3 urutan per blok, masing-masing [kueri, PEMISAH, kandidat],
    // dan skornya keluar langsung dari kepala linear -- tidak ada dua vektor yang
    // dibandingkan, jadi tidak ada suhu dan tidak ada normalisasi L2.
    // Mengembalikan urutan gabungan DAN posisi awal bagian kandidat, karena rerata
    // hanya diambil atas bagian itu -- lihat catatan dilusi kueri di bawah.
    auto rakit = [&](const std::vector<int>& q, const std::vector<int>& kand, int* awal) {
        // Kueri dipertahankan utuh sampai T/2-1; sisanya untuk kandidat. Pemotongan
        // hampir tidak pernah terjadi (p99 urutan tunggal 29 token), tapi kalau terjadi
        // yang dipotong KANDIDAT -- kehilangan kueri akan membuat soalnya tak terjawab.
        std::vector<int> g;
        int batas_q = T / 2 - 1;
        for (size_t i = 0; i < q.size() && static_cast<int>(g.size()) < batas_q; ++i)
            g.push_back(q[i]);
        g.push_back(PEMISAH);
        *awal = static_cast<int>(g.size());     // kandidat mulai SESUDAH pemisah
        for (size_t i = 0; i < kand.size() && static_cast<int>(g.size()) < T; ++i)
            g.push_back(kand[i]);
        return g;
    };

    auto proses_blok = [&](const Blok& b, bool latih_mode, double skala_loss,
                            double* loss_out) {
        const int K = static_cast<int>(b.kandidat.size());
        std::vector<TensorPtr> h_semua;
        std::vector<int> isi_semua, awal_semua;
        std::vector<std::vector<int>> gab_semua;

        for (int i = 0; i < K; ++i) {
            int awal = 0;
            gab_semua.push_back(rakit(b.kueri, b.kandidat[i], &awal));
            awal_semua.push_back(awal);
            int isi = static_cast<int>(gab_semua.back().size());
            if (isi < 1) isi = 1;
            forward_batang_gpu(m, gab_semua.back(), isi);
            h_semua.push_back(unduh_batang(m));
            isi_semua.push_back(isi);
        }

        std::vector<TensorPtr> sk;
        for (int i = 0; i < K; ++i)
            // RERATA HANYA BAGIAN KANDIDAT, bukan seluruh urutan.
            //
            // Ketiga urutan satu blok berbagi kueri yang SAMA PERSIS. Merata-ratakan
            // seluruhnya membuat separuh isi tiap vektor identik antar kandidat, dan
            // perbedaan yang menentukan jawaban terencerkan sebelum diskor. Terukur pada
            // panjang khas: kemiripan antar vektor kandidat +0,56/+0,45/+0,42 lawan
            // +0,15/-0,04/-0,08 di bi-encoder.
            //
            // Posisi kueri TETAP ikut forward, jadi attention tetap mempertemukan kueri
            // dan kandidat -- itu seluruh alasan cross-encoder ada. Yang dibuang cuma
            // sumbangannya ke RATA-RATA.
            sk.push_back(matmul(relu_tensor(
                             matmul(rerata_rentang(h_semua[i], awal_semua[i],
                                                    isi_semua[i]), W1_skor)),
                         W2_skor));
        auto skor = kali_skalar(transpos(gabung_baris(sk)), skala_logit);   // (1, K)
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
        for (int i = 0; i < K; ++i) {
            forward_batang_gpu(m, gab_semua[i], isi_semua[i]);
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
    int langkah_t = 0;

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
                // W_skor dilangkahkan di titik yang SAMA dengan parameter GPU, memakai
                // langkah_t yang sama supaya koreksi bias Adam-nya sinkron.
                adam_step(W1_skor, st_W1, lr, langkah_t, WD);
                adam_step(W2_skor, st_W2, lr, langkah_t, WD);
                std::fill(W1_skor->grad.begin(), W1_skor->grad.end(), 0.0);
                std::fill(W2_skor->grad.begin(), W2_skor->grad.end(), 0.0);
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
                simpan_titik(m, model_cpu, cfg, st, DASAR, Wkep,
                     std::vector<const AdamState*>{&st_W1, &st_W2});
            }
        }
        if (dalam_batch > 0) {
            gpu_clip_grad_norm(m, 1.0);
            gpu_adam_step_model(m, lr, ++langkah_t, WD);
            gpu_zero_all_grad(m);
            adam_step(W1_skor, st_W1, lr, langkah_t, WD);
            adam_step(W2_skor, st_W2, lr, langkah_t, WD);
            std::fill(W1_skor->grad.begin(), W1_skor->grad.end(), 0.0);
            std::fill(W2_skor->grad.begin(), W2_skor->grad.end(), 0.0);
        }
        st.epoch = ep + 1; st.blok_selesai = 0; st.loss_akum = 0.0; st.n_akum = 0;
        st.langkah_t = langkah_t;
        simpan_titik(m, model_cpu, cfg, st, DASAR, Wkep,
                     std::vector<const AdamState*>{&st_W1, &st_W2});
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
