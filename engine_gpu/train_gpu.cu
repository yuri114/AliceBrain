// Entry point training AliceBrain versi GPU full-residency -- CERMINAN
// train.cpp (resep, urutan langkah, format checkpoint, contoh teks tiap epoch
// SEMUA sama), tapi forward+backward+optimizer jalan di GPU.
//
// Dijalankan DARI ROOT AliceBrain (sama kayak train.exe), karena path data &
// checkpoint-nya relatif ke situ:
//   ./train_gpu.exe [seed] [ckpt] [resep] [wd] [epoch/ronde] [puncak_ronde_lanjut] [seq_len]
//
// Resep (semua sudah diuji produksi penuh, angkanya di RENCANA_PERBAIKAN.md):
//   adagrad (DEFAULT) -- AdaGrad lr=0,05, tanpa clip. Val perplexity 394,1.
//   adam              -- Adam lr=1e-3 + warmup + clip, lr KONSTAN sesudah
//                        warmup. Menang 19% di Ronde 1 tapi mandek di Ronde 2,
//                        final 404,5 (lebih buruk).
//   adam_cosine       -- sama seperti adam TAPI lr meluruh cosine sampai
//                        0,05x di akhir TIAP RONDE. Menjawab kelemahan 'adam'
//                        (memantul di dekat minimum, tidak mengendap).
//   adam_cosine1      -- cosine TUNGGAL sepanjang SELURUH training (tidak
//                        di-restart tiap ronde). Menjawab efek samping
//                        'adam_cosine': di batas ronde lr dihentak balik 20x
//                        bersamaan dengan blok baru, dan Ronde 2 epoch 1 selalu
//                        memburuk tajam (473,6 / 486,4 / 530,6 di tiga run).
//
// Checkpoint: bobot diunduh ke ModelTransformer CPU lalu ditulis pakai
// simpan_model() yang SUDAH ADA -> format DIJAMIN identik sama checkpoint
// train.cpp, bisa saling tukar. Begitu juga generate contoh teks: pakai
// generate_teks() yang sudah terverifikasi, bukan implementasi GPU baru.
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include "gpu_transformer.cuh"
#include "gpu_berkas.cuh"
#include "gpu_acak.cuh"
#include "../tokenizer/bpe.hpp"
#include "../generate_util.hpp"

// BATCH_K=1 -- resep adam SENGAJA TIDAK memakai gradient accumulation.
// Diukur di uji trajectory: Adam tanpa batching jauh lebih baik (ppl 147)
// daripada Adam + batching K=8 (ppl 1007), karena batching memotong jumlah
// langkah optimizer jadi 1/8. Knob-nya dipertahankan kalau nanti mau diuji lagi.
constexpr int BATCH_K = 1;

// Interval penyimpanan state DI TENGAH epoch. Dulu state cuma ditulis di batas epoch;
// itu memadai waktu epoch 33 menit, tapi di korpus 200 MB epoch jadi 5,3 jam dan di
// korpus penuh 659,7 MB jadi 16,8 jam -- menekan henti di tengah epoch membuang seluruh
// jam-jam itu. 20.000 chunk ~= 12,6 menit di laptop ini (terukur 0,0379 detik/chunk),
// jadi paling banyak segitu yang hilang. Biayanya kecil: sekali simpan ~1-2 detik untuk
// bobot + state optimizer, jadi <0,3% dari waktu training.
constexpr int SIMPAN_TIAP_CHUNK = 20000;
constexpr int WARMUP_STEPS = 100;
// DIUKUR di arsitektur sekarang (engine_gpu/probe_grad_norm.cu, d_model=96 +
// weight tying): p50=92, p90=116, p99=186, maks=245. Ambang 200 hanya memangkas
// lonjakan sesungguhnya (~1% teratas). CATATAN: angka lama 100 diukur di
// d_model=64 TANPA tying -- kalau dipakai di sini akan memangkas ~separuh
// langkah dan mencekik training. Ukur ulang kalau arsitektur berubah lagi.
constexpr double MAX_GRAD_NORM = 200.0;
// AUDIT 3 Nov 2026: ambang di atas diukur 19 Agu di d_model 96, BATCH 1 -- tak pernah diperiksa lagi sesudah batch 16
// (gradien dirata-rata -> norma mengecil) dan d464. Kini bisa ditimpa (flag `clip=<x>` sesudah argv[21]) dan normanya
// DICATAT tiap langkah; sebarannya dicetak di akhir epoch. Tanpa flag = ambang 200 persis seperti sebelumnya.
static double g_ambang_clip = MAX_GRAD_NORM;
static std::vector<double> g_norma;
#ifdef GK_TUNDA
// K4 (23 Des 2026): clip & pencatatan norma di device tanpa sinkronisasi; norma ditarik ke g_norma di akhir epoch.
static void clip_catat(GpuModel& model) { gpu_clip_grad_norm_tunda(model, g_ambang_clip); }
#else
static void clip_catat(GpuModel& model) { g_norma.push_back(gpu_clip_grad_norm(model, g_ambang_clip)); }
#endif
static void cetak_norma() {
    if (g_norma.empty()) return;
    std::vector<double> s = g_norma;
    std::sort(s.begin(), s.end());
    auto q = [&](double f) { return s[std::min(s.size() - 1, static_cast<size_t>(f * s.size()))]; };
    size_t kena = static_cast<size_t>(std::count_if(s.begin(), s.end(), [](double x) { return x > g_ambang_clip; }));
    std::cout << "  norma gradien (" << s.size() << " langkah): p50 " << std::setprecision(3) << q(0.5) << " p90 " << q(0.9)
              << " p99 " << q(0.99) << " maks " << s.back() << " | dipangkas (> " << g_ambang_clip << ") "
              << std::setprecision(2) << 100.0 * kena / s.size() << "%" << std::endl;
    g_norma.clear();
}
// A7 -- weight decay (AdamW). Menyerang overfitting yang TERUKUR: jurang
// train/val. Hanya dipakai resep adam/adam_cosine.
// Riwayat penyetelan (semua run produksi penuh, seed 42, dibandingkan lewat
// eval_checkpoint.exe):
//   0     -> val 370,6 | jurang train/val 2,65x
//   0,01  -> val 353,7 | jurang 2,49x
//   0,03  -> val 337,1 | model terbaik pindah ke epoch TERAKHIR (overfit hilang)
//   0,05  -> val 329,9 | val masih menurun di epoch terakhir  <-- DEFAULT sekarang
// Trennya BELUM mentok; 0,08/0,1 layak dicoba. Ditimpa lewat argumen ke-5
// supaya penyetelan tidak perlu compile ulang.
constexpr double WEIGHT_DECAY_DEFAULT = 0.05;

// Satu epoch training. `global_step` dibawa lintas epoch (dalam satu ronde)
// buat warmup & bias-correction Adam; diabaikan di resep adagrad.
// `total_langkah_ronde` dipakai resep adam_cosine buat menghitung posisi dalam
// jadwal peluruhan. Dihitung PER RONDE (bukan seluruh training) karena di batas
// ronde state optimizer direset dan readout direinit -- jadi tiap ronde memang
// mulai "segar" lalu mengendap, mirip perilaku AdaGrad yang akumulatornya juga
// direset per ronde.
//
// `chunk_mulai` > 0 berarti melanjutkan epoch yang terputus. Pengacakan urutan chunk
// SENGAJA dipindah ke pemanggil: supaya bisa melanjutkan di tengah epoch, urutan yang
// sama persis harus bisa disusun ulang, dan itu menuntut keadaan RNG SEBELUM shuffle --
// sesuatu yang hanya pemanggil bisa simpan ke file state.
//
// `loss_awal`/`token_awal` membawa akumulasi dari potongan epoch sebelum terputus, supaya
// loss yang dilaporkan di akhir epoch tetap rata-rata SELURUH epoch, bukan cuma sisanya.
double latih_satu_epoch_gpu(GpuModel& model, int seq_len, std::vector<int>& train_tokens,
                             std::vector<int>& urutan_chunk,
                             const std::string& resep, double lr_dasar, int& global_step,
                             int total_langkah_ronde, double weight_decay,
                             int& langkah_total, int total_langkah_seluruh,
                             int chunk_mulai, double loss_awal, long long token_awal,
                             const std::function<void(int, double, long long)>& simpan_titik,
                             int offset = 0, int batch = 1) {
    double total_loss = loss_awal;
    long long total_token = token_awal;

    auto satu_chunk = [&](int idx_chunk, bool nolkan_grad_dulu) {
        // `offset` (29 Sep 2026): pergeseran awal chunk untuk epoch ini, lihat OFFSET_ACAK.
        int posisi = offset + idx_chunk * seq_len;
        std::vector<int> input_chunk(train_tokens.begin() + posisi, train_tokens.begin() + posisi + seq_len);
        std::vector<int> target_chunk(train_tokens.begin() + posisi + 1, train_tokens.begin() + posisi + seq_len + 1);
        float loss = gpu_forward(model, input_chunk, target_chunk);
        gpu_backward(model, nolkan_grad_dulu);
        total_loss += loss;
        total_token += seq_len;
    };

    if (resep == "adagrad") {
        for (size_t i = static_cast<size_t>(chunk_mulai); i < urutan_chunk.size(); ++i) {
            satu_chunk(urutan_chunk[i], true);
            gpu_adagrad_step_model(model, static_cast<float>(lr_dasar));
            if ((i + 1) % SIMPAN_TIAP_CHUNK == 0)
                simpan_titik(static_cast<int>(i + 1), total_loss, total_token);
        }
    } else if (batch > 1) {
        // BATCHING PARALEL (29 Sep 2026, audit temuan #3): `batch` chunk dihitung SEKALIGUS di
        // GPU (gpu_forward_batch), gradiennya = rata-rata per chunk (skala 1/k, sama seperti
        // BATCH_K), lalu SATU langkah Adam. Kesetaraan gradien dengan akumulasi satu-per-satu
        // diverifikasi di engine_gpu/test_batch_setara.cu (selisih ~5e-7, orde derau atomicAdd).
        // Beda dinamika dari batch=1: langkah optimizer per epoch jadi 1/batch -- lr perlu disetel.
        std::vector<int> buf_in(static_cast<size_t>(batch) * seq_len), buf_tg(static_cast<size_t>(batch) * seq_len);
#ifdef GK_TUNDA
        // K4: loss dijumlah di device; host membacanya hanya di titik simpan & akhir epoch (total_loss tetap = loss_awal).
        gpu_loss_tunda_mulai(model);
        auto loss_kini = [&] { return total_loss + gpu_loss_tunda_ambil(model); };
#else
        auto loss_kini = [&] { return total_loss; };
#endif
        for (size_t mulai = static_cast<size_t>(chunk_mulai); mulai < urutan_chunk.size(); mulai += batch) {
            size_t selesai = std::min(urutan_chunk.size(), mulai + static_cast<size_t>(batch));
            int k_aktual = static_cast<int>(selesai - mulai);
            double lr;
            if (resep == "adam_cosine")
                lr = lr_cosine_dengan_warmup(lr_dasar, global_step, WARMUP_STEPS, total_langkah_ronde);
            else if (resep == "adam_cosine1")
                lr = lr_cosine_dengan_warmup(lr_dasar, langkah_total, WARMUP_STEPS, total_langkah_seluruh);
            else
                lr = lr_dengan_warmup(lr_dasar, global_step, WARMUP_STEPS);
            for (int b = 0; b < k_aktual; ++b) {
                int posisi = offset + urutan_chunk[mulai + b] * seq_len;
                std::copy(train_tokens.begin() + posisi, train_tokens.begin() + posisi + seq_len, buf_in.begin() + b * seq_len);
                std::copy(train_tokens.begin() + posisi + 1, train_tokens.begin() + posisi + seq_len + 1, buf_tg.begin() + b * seq_len);
            }
            total_loss += gpu_forward_batch(model, buf_in.data(), buf_tg.data(), k_aktual);
            total_token += static_cast<long long>(k_aktual) * seq_len;
            gpu_backward(model, true);
            gpu_scale_all_grad(model, 1.0 / k_aktual);
            clip_catat(model);
            gpu_adam_step_model(model, lr, global_step + 1, weight_decay);
            ++global_step;
            ++langkah_total;
            // Simpan saat MELEWATI kelipatan SIMPAN_TIAP_CHUNK (batch jarang membaginya tepat).
            // Titik simpan selalu di batas batch, jadi resume dengan batch yang SAMA
            // mengelompokkan chunk persis seperti run yang tidak terputus.
            if (selesai / SIMPAN_TIAP_CHUNK > mulai / SIMPAN_TIAP_CHUNK)
                simpan_titik(static_cast<int>(selesai), loss_kini(), total_token);
        }
#ifdef GK_TUNDA
        total_loss += gpu_loss_tunda_selesai(model);
#endif
    } else {
        for (size_t mulai = static_cast<size_t>(chunk_mulai); mulai < urutan_chunk.size(); mulai += BATCH_K) {
            size_t selesai = std::min(urutan_chunk.size(), mulai + static_cast<size_t>(BATCH_K));
            int k_aktual = static_cast<int>(selesai - mulai);
            // PENTING -- dua penghitung yang BERBEDA, sengaja dipisah:
            //   global_step   : reset tiap ronde. Dipakai koreksi bias Adam, yang
            //                   WAJIB ikut reset karena state m/v juga dinolkan di
            //                   batas ronde. Kalau tidak, langkah pertama Ronde 2
            //                   jadi ~3x terlalu besar (m,v masih 0 tapi koreksi
            //                   biasnya sudah ~1).
            //   langkah_total : TIDAK reset. Dipakai jadwal lr resep 'adam_cosine1'.
            double lr;
            if (resep == "adam_cosine")
                lr = lr_cosine_dengan_warmup(lr_dasar, global_step, WARMUP_STEPS, total_langkah_ronde);
            else if (resep == "adam_cosine1")
                lr = lr_cosine_dengan_warmup(lr_dasar, langkah_total, WARMUP_STEPS, total_langkah_seluruh);
            else
                lr = lr_dengan_warmup(lr_dasar, global_step, WARMUP_STEPS);
            for (size_t bi = mulai; bi < selesai; ++bi) satu_chunk(urutan_chunk[bi], bi == mulai);
            gpu_scale_all_grad(model, 1.0 / k_aktual);
            clip_catat(model);
            gpu_adam_step_model(model, lr, global_step + 1, weight_decay);
            ++global_step;
            ++langkah_total;
            if (selesai % SIMPAN_TIAP_CHUNK == 0)
                simpan_titik(static_cast<int>(selesai), total_loss, total_token);
        }
    }
#ifdef GK_TUNDA
    { auto v = gpu_ambil_norma(model); g_norma.insert(g_norma.end(), v.begin(), v.end()); }
#endif
    return total_loss / total_token;
}

double hitung_val_loss_gpu(GpuModel& model, int seq_len, std::vector<int>& val_tokens, int jumlah_chunk_val,
                           int batch = 1) {
    double total = 0.0;
    long long tok = 0;
    if (batch > 1) {
        // Loss per baris dijumlah di kedua jalur, jadi hasilnya sama (selain urutan penjumlahan float).
        for (int mulai = 0; mulai < jumlah_chunk_val; mulai += batch) {
            int k = std::min(batch, jumlah_chunk_val - mulai);
            int posisi = mulai * seq_len;
            std::vector<int> in(val_tokens.begin() + posisi, val_tokens.begin() + posisi + k * seq_len);
            std::vector<int> tg(val_tokens.begin() + posisi + 1, val_tokens.begin() + posisi + k * seq_len + 1);
            total += gpu_forward_batch(model, in.data(), tg.data(), k);
            tok += static_cast<long long>(k) * seq_len;
        }
        return total / tok;
    }
    for (int idx_chunk = 0; idx_chunk < jumlah_chunk_val; ++idx_chunk) {
        int posisi = idx_chunk * seq_len;
        std::vector<int> input_chunk(val_tokens.begin() + posisi, val_tokens.begin() + posisi + seq_len);
        std::vector<int> target_chunk(val_tokens.begin() + posisi + 1, val_tokens.begin() + posisi + seq_len + 1);
        total += gpu_forward(model, input_chunk, target_chunk);  // forward saja, gak ada backward/update
        tok += seq_len;
    }
    return total / tok;
}

// --- Cache token hasil encode -------------------------------------------------
//
// KENAPA ADA: encode BPE berjalan ~117 KB/detik (terukur: 21,6 MB -> 185 detik), jadi
// korpus 200 MB memakan ~28 menit SETIAP kali program dijalankan -- termasuk setiap
// resume. Padahal kemampuan jeda-lanjut itu justru alasan training dipindah dari Colab
// ke lokal; menunggu setengah jam sebelum epoch pertama mulai menggerus alasan itu.
// Encode bersifat murni (file sama + vocab sama -> token sama), jadi hasilnya aman
// disimpan dan dipakai ulang.
//
// KEAMANAN CACHE BASI: header menyimpan ukuran file sumber DAN ukuran vocab. Kalau salah
// satu tidak cocok, cache diabaikan dan encode diulang. Jadi mengganti korpus atau
// melatih ulang vocab tidak bisa diam-diam memakai token lama -- kegagalan paling
// berbahaya di sini justru yang tidak terlihat.
namespace {

const char CACHE_MAGIC[8] = {'A', 'L', 'T', 'O', 'K', 'v', '0', '1'};

std::string path_cache_token(const std::string& sumber) { return sumber + ".tok"; }

// Ukuran diambil dari disk (mode biner), BUKAN dari panjang string hasil muat_file --
// di Windows terjemahan CRLF membuat keduanya berbeda, dan patokan yang tidak konsisten
// akan membatalkan cache yang sebenarnya masih sah di setiap run.
unsigned long long ukuran_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return 0;
    return static_cast<unsigned long long>(f.tellg());
}

bool muat_cache_token(const std::string& sumber, unsigned long long ukuran_sumber,
                      int vocab_size, std::vector<bpe::TokenId>& keluar) {
    std::ifstream f(path_cache_token(sumber), std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, CACHE_MAGIC, 8) != 0) return false;
    unsigned long long src = 0, vs = 0, n = 0;
    f.read(reinterpret_cast<char*>(&src), sizeof src);
    f.read(reinterpret_cast<char*>(&vs), sizeof vs);
    f.read(reinterpret_cast<char*>(&n), sizeof n);
    if (!f) return false;
    if (src != ukuran_sumber) {
        std::cout << "  (cache token diabaikan: ukuran file sumber berubah)\n";
        return false;
    }
    if (vs != static_cast<unsigned long long>(vocab_size)) {
        std::cout << "  (cache token diabaikan: ukuran vocab berubah)\n";
        return false;
    }
    // Batas kewarasan: 8 miliar token jauh di atas apa pun yang masuk akal di sini, tapi
    // cukup rendah untuk menahan header rusak meminta alokasi raksasa.
    if (n > 8000000000ULL) return false;
    keluar.resize(static_cast<size_t>(n));
    if (n) f.read(reinterpret_cast<char*>(keluar.data()),
                  static_cast<std::streamsize>(n * sizeof(bpe::TokenId)));
    if (!f) { keluar.clear(); return false; }   // cache terpotong -- encode ulang
    return true;
}

void simpan_cache_token(const std::string& sumber, unsigned long long ukuran_sumber,
                        int vocab_size, const std::vector<bpe::TokenId>& token) {
    // Tulis ke .tmp lalu rename -- pola yang sama dipakai file state training, supaya
    // proses yang dihentikan di tengah penulisan tidak meninggalkan cache terpotong.
    const std::string akhir = path_cache_token(sumber);
    const std::string sementara = akhir + ".tmp";
    {
        std::ofstream f(sementara, std::ios::binary);
        if (!f) return;
        unsigned long long vs = static_cast<unsigned long long>(vocab_size);
        unsigned long long n = static_cast<unsigned long long>(token.size());
        f.write(CACHE_MAGIC, 8);
        f.write(reinterpret_cast<const char*>(&ukuran_sumber), sizeof ukuran_sumber);
        f.write(reinterpret_cast<const char*>(&vs), sizeof vs);
        f.write(reinterpret_cast<const char*>(&n), sizeof n);
        if (n) f.write(reinterpret_cast<const char*>(token.data()),
                       static_cast<std::streamsize>(n * sizeof(bpe::TokenId)));
        if (!f) return;
    }
    ganti_atomik(sementara, akhir);   // audit 8 Des: dulu remove+rename (ada celah berkas hilang)
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << "versi exe: " << ALICE_VERSI << "\n";
    std::mt19937 rng = (argc >= 2) ? std::mt19937(static_cast<unsigned int>(std::stoul(argv[1])))
                                     : std::mt19937(std::random_device{}());
    const std::string CHECKPOINT_PATH = (argc >= 3) ? argv[2] : "checkpoints/model.bin";
    // Turunan otomatis: "checkpoints/model.bin" -> "checkpoints/model_terakhir.bin"
    const std::string CHECKPOINT_PATH_TERAKHIR = [&] {
        size_t titik = CHECKPOINT_PATH.rfind('.');
        return (titik == std::string::npos) ? CHECKPOINT_PATH + "_terakhir"
                                             : CHECKPOINT_PATH.substr(0, titik) + "_terakhir" + CHECKPOINT_PATH.substr(titik);
    }();
    double val_terbaik = std::numeric_limits<double>::infinity();
    int ronde_terbaik = 0, epoch_terbaik = 0;
    // DEFAULT "adam_cosine" (A5, 19 Agu 2026) -- val perplexity 376,1, terbaik
    // dari tiga resep (adagrad 394,1; adam lr-konstan 404,5). Dugaan di A4
    // TERBUKTI: yang kurang dari Adam memang peluruhan lr, bukan optimizernya.
    const std::string resep = (argc >= 4) ? argv[3] : "adam_cosine";
    const double WEIGHT_DECAY = (argc >= 5) ? std::stod(argv[4]) : WEIGHT_DECAY_DEFAULT;
    // A9 -- jumlah epoch per ronde, juga argumen runtime.
    // Bukti kenapa perlu dinaikkan: di run wd=0,03 DAN wd=0,05, model TERBAIK
    // jatuh di epoch TERAKHIR dan val masih menurun (341,4->337,1 dan
    // 340,0->329,9). Artinya training dipotong sebelum selesai membaik. Dulu
    // menambah epoch percuma karena model keburu overfit; sesudah weight decay
    // tidak lagi.
    // TERUKUR: dengan wd=0,05, KEDUA ronde memuncak di epoch 8 lalu naik tipis di
    // epoch 9 (R1: 355,8 -> 357,2; R2: 323,9 -> 325,2). Jadi 8 adalah titiknya.
    //   5 epoch -> val 329,9 | 9 epoch -> val 323,9 (terbaik di epoch 8)
    const int EPOCH_PER_ROUND = (argc >= 6) ? std::stoi(argv[5]) : 8;
    // A5c -- puncak lr untuk ronde SESUDAH ronde 1, sebagai kelipatan lr dasar.
    // 1,0 = perilaku lama (jadwal per-ronde di-restart penuh).
    // Alasannya terukur: jadwal per-ronde menghentak lr balik 20x di batas ronde
    // dan Ronde 2 epoch 1 SELALU memburuk (473,6 / 486,4 / 530,6). Jadwal tunggal
    // (A5b) menghapus hentakan itu (405,8, MEMBAIK) tapi kalah di akhir karena
    // Ronde 1 tidak sempat mengendap (428,4 vs 355,8). Menurunkan puncak Ronde 2
    // mengambil kelebihan keduanya: Ronde 1 tetap mengendap penuh, hentakannya kecil.
    const double PUNCAK_RONDE_LANJUT = (argc >= 7) ? std::stod(argv[6]) : 1.0;
    if (resep != "adagrad" && resep != "adam" && resep != "adam_cosine" && resep != "adam_cosine1") {
        std::cerr << "Resep gak dikenal: " << resep
                   << " (pilih 'adagrad', 'adam', 'adam_cosine', atau 'adam_cosine1')\n";
        return 1;
    }

    // Dibaca lebih awal dari sebelumnya: dua path ini menentukan apakah corpus dasar
    // data/corpus_id.txt perlu dimuat sama sekali. Di mode split EKSPLISIT ia tidak
    // pernah dipakai (semua_token hanya dibaca di jalur split 90/10 di bawah), jadi
    // memuat + meng-encode-nya membuang ~39 detik tiap run tanpa hasil apa pun.
    const std::string PATH_TRAIN = (argc >= 13) ? argv[12] : "";
    const std::string PATH_VAL = (argc >= 14) ? argv[13] : "";
    const bool split_eksplisit = !PATH_TRAIN.empty() && !PATH_VAL.empty();

    // --- 1. Corpus ---
    std::string teks;
    if (!split_eksplisit) {
        std::cout << "Memuat corpus...\n";
        teks = muat_file("data/corpus_id.txt");
        std::cout << "  " << teks.size() << " byte\n\n";
    }

    // --- 2. Vocab BPE (WAJIB sudah ada -- versi GPU ini gak melatih vocab baru,
    //        beda dari train.cpp; kalau belum ada, jalanin train.cpp/bpe_cli dulu) ---
    // Argumen ke-19 (opsional): path vocab. DEFAULT tetap data/vocab_wiki.bpe supaya
    // SELURUH eksperimen lama terulang persis tanpa mengubah satu argumen pun.
    //
    // Dibutuhkan sejak uji REBALANCE DISTRIBUSI PARAMETER (11 Sep 2026): di konfigurasi
    // vocab 8000 / d_model 256, 71,4% parameter model ada di tabel kosakata dan cuma
    // 27,4% di blok transformer -- porsi terbesar di bagian yang MENGHAFAL, bukan yang
    // MENGGENERALISASI. Menurunkan vocab ke 4000 membebaskan ~1 juta parameter.
    //
    // PERINGATAN: vocab berbeda membuat PERPLEXITY TIDAK SEBANDING (jumlah kelas dan
    // jumlah token per teks dua-duanya berubah). Perbandingan lintas vocab WAJIB memakai
    // bit per byte.
    const std::string VOCAB_PATH = (argc >= 19) ? argv[18] : "data/vocab_wiki.bpe";
    {
        std::ifstream cek(VOCAB_PATH, std::ios::binary);
        if (!cek) {
            std::cerr << "Vocab " << VOCAB_PATH << " gak ada. Latih dulu lewat train.cpp atau tokenizer/bpe_cli.\n";
            return 1;
        }
    }
    bpe::BPEVocab vocab = bpe::muat_vocab(VOCAB_PATH);
    int vocab_size = static_cast<int>(vocab.id_ke_bytes.size());
    // Path ikut dicetak: knob runtime yang tidak tercetak bikin dua log tidak bisa
    // dibedakan isinya -- dan sejak vocab bisa diganti, itu jadi beda yang menentukan.
    std::cout << "Vocab BPE: " << vocab_size << " token (" << VOCAB_PATH << ")\n\n";

    // --- 3. Encode ---
    std::vector<bpe::TokenId> semua_token;
    if (!split_eksplisit) {
        std::cout << "Encode corpus...\n";
        auto t_enc0 = std::chrono::steady_clock::now();
        semua_token = bpe::encode(teks, vocab);
        auto t_enc1 = std::chrono::steady_clock::now();
        std::cout << "  " << semua_token.size() << " token, "
                  << std::chrono::duration<double>(t_enc1 - t_enc0).count() << " detik\n\n";
    }

    // Argumen ke-12 & ke-13: file train & validasi EKSPLISIT. Kalau diisi, split 90/10
    // di bawah TIDAK dipakai sama sekali (begitu juga fraksi_train & tambahan_mb).
    //
    // Alasannya terukur: split 90/10 lama memberi set validasi ~33 artikel Wikipedia dari
    // 332 artikel PERTAMA dump, dan diagnostik 24 Agu membuktikan set itu sudah JENUH --
    // dua model yang di sana tak bisa dibedakan (144,1 vs 143,3) ternyata berbeda 3,86x
    // di teks lain (314,2 vs 81,5). Metriknya berhenti melacak kualitas model, sehingga
    // "kapasitas mentok" dan "data mentok" kemungkinan artefak pengukuran.
    //
    // Split baru dibuat data_prep/buat_split_acak.py: validasi diambil ACAK dari SELURUH
    // dump (ratusan artikel, bukan 33) dan dikecualikan dari train lewat indeksnya.
    // Sampling acak juga menghapus bias kedekatan -- dengan irisan berurutan, korpus yang
    // lebih panjang selalu lebih "dekat" ke teks uji mana pun yang diambil sesudahnya.
    // Dideklarasikan DI LUAR cabang karena ikut dicetak di ringkasan di bawah.
    // Keduanya hanya bermakna di jalur split 90/10; di jalur eksplisit nilainya
    // tetap default dan diabaikan.
    double fraksi_train = 1.0;
    double tambahan_mb = 0.0;

    std::vector<int> train_tokens, val_tokens;
    if (split_eksplisit) {
        std::cout << "Split EKSPLISIT (bukan 90/10):\n";
        for (int sisi = 0; sisi < 2; ++sisi) {
            const std::string& p = sisi == 0 ? PATH_TRAIN : PATH_VAL;
            const unsigned long long ukuran = ukuran_file(p);
            std::vector<bpe::TokenId> tok;
            auto t0 = std::chrono::steady_clock::now();
            const bool dari_cache = muat_cache_token(p, ukuran, vocab_size, tok);
            if (!dari_cache) {
                std::string t = muat_file(p);
                tok = bpe::encode(t, vocab);
                simpan_cache_token(p, ukuran, vocab_size, tok);
            }
            auto t1 = std::chrono::steady_clock::now();
            std::cout << "  " << p << ": " << ukuran << " byte -> " << tok.size() << " token, "
                      << std::chrono::duration<double>(t1 - t0).count() << " detik"
                      << (dari_cache ? "  [dari cache]" : "  [encode, cache ditulis]") << "\n";
            (sisi == 0 ? train_tokens : val_tokens).assign(tok.begin(), tok.end());
        }
        std::cout << "\n";
    } else {

    size_t titik_split = static_cast<size_t>(semua_token.size() * 0.9);
    train_tokens.assign(semua_token.begin(), semua_token.begin() + titik_split);
    val_tokens.assign(semua_token.begin() + titik_split, semua_token.end());

    // Argumen ke-8: pakai hanya sebagian data TRAINING (default 1,0 = semuanya).
    // Dipotong SESUDAH split, jadi set validasi TIDAK tersentuh -- angkanya tetap
    // sebanding langsung dengan run lain. Gunanya mengukur kemiringan kurva
    // data -> perplexity secara murah, buat memutuskan apakah memperbesar korpus
    // (A10) sepadan sebelum menghabiskan berjam-jam mengunduh & melatih.
    fraksi_train = (argc >= 9) ? std::stod(argv[8]) : 1.0;
    if (fraksi_train < 1.0) {
        size_t dipakai = static_cast<size_t>(train_tokens.size() * fraksi_train);
        train_tokens.resize(dipakai);
    }
    // A10 -- argumen ke-9: MB korpus TAMBAHAN yang disambungkan ke bagian TRAIN saja
    // (data/corpus_id_tambahan.txt, dihasilkan data_prep/extract_wikipedia_id_tambahan.py).
    //
    // Sengaja lewat file TERPISAH, bukan memperbesar corpus_id.txt: pembagian train/val
    // di atas itu 90/10 dari SATU file, jadi kalau corpus_id.txt membesar set validasinya
    // ikut bergeser dan seluruh angka acuan (306,9 dst) tidak sebanding lagi. Dengan cara
    // ini set validasi dan vocab BPE tetap PERSIS sama -- perplexity bisa dibandingkan
    // langsung dengan run mana pun sebelumnya.
    //
    // Kenapa ini tuas terbesar: probe separuh korpus mengukur 604,8 vs 306,9 (97% lebih
    // buruk) dengan jurang train/val meledak 3,1x -> 9,1x. Rasio token/parameter cuma
    // 1,04 sementara acuan Chinchilla ~20 -- model ini kekurangan data, bukan kapasitas.
    tambahan_mb = (argc >= 10) ? std::stod(argv[9]) : 0.0;
    if (tambahan_mb > 0.0) {
        std::string teks_tambahan = muat_file("data/corpus_id_tambahan.txt");
        size_t batas = static_cast<size_t>(tambahan_mb * 1024 * 1024);
        if (batas < teks_tambahan.size()) teks_tambahan.resize(batas);
        std::cout << "Encode korpus tambahan (" << teks_tambahan.size() << " byte)...\n";
        auto t_add0 = std::chrono::steady_clock::now();
        std::vector<bpe::TokenId> token_tambahan = bpe::encode(teks_tambahan, vocab);
        auto t_add1 = std::chrono::steady_clock::now();
        std::cout << "  +" << token_tambahan.size() << " token, "
                  << std::chrono::duration<double>(t_add1 - t_add0).count() << " detik\n\n";
        train_tokens.insert(train_tokens.end(), token_tambahan.begin(), token_tambahan.end());
    }
    }   // tutup cabang split 90/10

    // FLAG fraksi=<f> (26 Des 2026, lintasan uji algoritma A0): pakai sebagian data training yang diambil RATA dari seluruh
    // korpus -- f bagian pertama dari TIAP blok 1 Mi token -- supaya komposisi sumbernya tetap. Kenapa bukan argumen ke-8:
    // (1) argumen ke-8 hanya berlaku di jalur split 90/10 (di split eksplisit diam-diam DIABAIKAN, ketahuan 26 Des);
    // (2) ia memotong AWAL korpus, padahal pretrain_dialog_colab5.txt diawali ~5,8% sumber lain (pasangan terjemahan formal,
    //     jarak JS 0,16 lawan ~0,002 antar-potongan sisanya) -> potong awal menggeser komposisi (f 0,5 -> porsi 5,8% jadi ~11,6%).
    // Dipakai utk anggaran "waktu GPU setara": kandidat yang lebih lambat dilatih dgn token lebih sedikit. Validasi tak tersentuh.
    double fraksi_rata = 1.0;
    for (int a = 22; a < argc; ++a) {
        const std::string f = argv[a];
        if (f.rfind("fraksi=", 0) == 0) fraksi_rata = std::stod(f.substr(7));
    }
    if (!(fraksi_rata > 0.0 && fraksi_rata <= 1.0)) { std::cerr << "fraksi=<f> harus di (0, 1], diberi " << fraksi_rata << "\n"; return 1; }
    if (fraksi_rata < 1.0) {
        const size_t BLOK = (size_t)1 << 20;
        std::vector<int> t;
        t.reserve((size_t)(train_tokens.size() * fraksi_rata) + BLOK);
        for (size_t b0 = 0; b0 < train_tokens.size(); b0 += BLOK) {
            const size_t len = std::min(BLOK, train_tokens.size() - b0);
            const size_t ambil = (size_t)std::llround((double)len * fraksi_rata);
            t.insert(t.end(), train_tokens.begin() + b0, train_tokens.begin() + b0 + ambil);
        }
        train_tokens.swap(t);
    }
    if (split_eksplisit && argc >= 9 && std::stod(argv[8]) < 1.0)
        std::cout << "PERINGATAN: argumen ke-8 (fraksi_train) DIABAIKAN di split eksplisit; pakai flag fraksi=<f>.\n";

    std::cout << "  " << train_tokens.size() << " token training, " << val_tokens.size() << " token validasi";
    if (fraksi_train < 1.0) std::cout << "  (train dipotong ke " << fraksi_train << "x)";
    if (fraksi_rata < 1.0) std::cout << "  (train diambil rata " << fraksi_rata << "x per blok 1 Mi token)";
    if (tambahan_mb > 0.0) std::cout << "  (+" << tambahan_mb << " MB korpus tambahan)";
    std::cout << "\n\n";

    // --- 4. Model: growing tanpa-freeze, 2 ronde -- lanjut dari checkpoint kalau ada ---
    // REBALANCE (A2+A3, 19 Agu 2026): d_model 64->96, d_ff 128->384 (4x d_model,
    // sesuai konvensi Transformer; sebelumnya cuma 2x). Dimungkinkan oleh weight
    // tying yang membebaskan 512.000 parameter -- total sekarang 1.005.248, masih
    // DI BAWAH model asli sebelum tying (1.102.656), tapi porsi Transformer naik
    // dari 11% ke 22%. Alasannya: telaah desain menemukan 94% parameter menumpuk
    // di antarmuka kosakata dan cuma 6% di Transformer, padahal di Transformer-lah
    // kemampuan generalisasi berada. d_head = 96/4 = 24.
    // A8 -- panjang konteks, bisa ditimpa lewat argumen ke-7.
    // Ongkos komputasinya BUKAN kuadratik dalam praktik: attention memang tumbuh
    // kuadratik, tapi porsinya cuma 2,4% dari kerja per epoch (76% ada di proyeksi
    // kosakata, yang jumlah tokennya tidak berubah). 64 -> 128 cuma +2,4% per epoch.
    // Yang MAHAL justru tersembunyi: token per epoch tetap, jadi jumlah langkah
    // optimizer TURUN SEPARUH (16.472 -> 8.236). Itu terbukti penting di model ini
    // (batching K=8 dulu bikin ppl 1007 vs 147 justru karena memotong langkah).
    // Kalau seq_len panjang kalah, curigai itu dulu -- ulang dengan epoch 2x.
    // KAPASITAS -- argumen ke-10 & ke-11. Default 96/384 = hasil rebalance A2/A3.
    //
    // Dinaikkan jadi argumen runtime karena bukti sekarang menunjuk ke sini: sesudah
    // korpus 4x dan 16 epoch/ronde, model UNDERFITTING. Tandanya (1) jurang train/val
    // TIDAK memburuk meski epoch digandakan (1,85x -> 1,88x) -- kalau kapasitas berlebih
    // jurang pasti melebar; (2) train perplexity masih 92,1, model belum memfitkan data
    // latihnya sendiri; (3) laju perbaikan per epoch melandai (-8,6% -> -3,0% -> -1,5%).
    //
    // Catatan: 96/384 disetel di `seq_len=64` DAN di bawah bug grid/blockDim yang bikin
    // 32 dari 96 dimensi LayerNorm tidak menerima gradient. Jadi kapasitas belum pernah
    // benar-benar disetel ulang sejak dua perubahan besar itu, apalagi sejak korpus 4x.
    //
    // d_model WAJIB habis dibagi n_head (d_head = d_model/n_head).
    const int N_HEAD = 4;
    const int D_MODEL = (argc >= 11) ? std::stoi(argv[10]) : 96;
    const int D_FF = (argc >= 12) ? std::stoi(argv[11]) : 384;
    if (D_MODEL % N_HEAD != 0) {
        std::cerr << "d_model (" << D_MODEL << ") harus habis dibagi n_head (" << N_HEAD << ").\n";
        return 1;
    }
    const int SEQ_LEN = (argc >= 8) ? std::stoi(argv[7]) : 64;
    // KEDALAMAN (n_layer akhir) -- argumen ke-15, default 2 seperti sebelumnya.
    //
    // Sampai 29 Agt 2026 angka ini DI-HARDCODE 2 dan tidak pernah sekali pun
    // divariasikan, padahal d_model/d_ff/seq_len/wd/epoch/korpus semuanya sudah
    // pernah disetel. Pembedahan parameter menunjukkan kenapa itu penting:
    // di d_model=160, embedding kosakata memakan 66,5% parameter (tabel pencarian,
    // bukan kapasitas penalaran) dan Transformer cuma 32,0%. Menambah KEDALAMAN
    // tidak membesarkan embedding, jadi porsi Transformer naik cepat:
    //     n_layer=2 -> 32,0%   n_layer=4 -> 48,5%   n_layer=6 -> 58,5%
    // Bandingkan menaikkan d_model ke 192: parameter +27% tapi porsi Transformer
    // cuma jadi 36%, karena embedding ikut membengkak.
    //
    // Ongkos waktunya juga menguntungkan: proyeksi kosakata (57,5% waktu per
    // langkah, diukur bench_produksi.cu) TIDAK terpengaruh kedalaman sama sekali.
    // Hanya bagian blok yang berlipat.
    //
    // CATATAN RESUME: `ronde_mulai = cfg.n_layer` diambil dari checkpoint. Jadi
    // menaikkan MAX_ROUND pada checkpoint lama akan MELANJUTKAN menambah blok
    // dari kedalaman yang sudah ada -- bukan mengulang dari nol. Itu disengaja
    // dan berguna, tapi hasilnya TIDAK sebanding dengan run yang dari awal
    // memakai MAX_ROUND besar (jadwal cosine tiap ronde berbeda).
    const int MAX_ROUND = (argc >= 15) ? std::stoi(argv[14]) : 2;
    // Siklus: satu jadwal cosine utuh. MAKS_SIKLUS=1 -> perilaku lama persis
    // (satu siklus per kedalaman, langsung tumbuh) sehingga run lama tetap
    // bisa direproduksi tanpa mengubah argumen apa pun.
    const int MAKS_SIKLUS = (argc >= 16) ? std::stoi(argv[15]) : 1;
    const double AMBANG_SATURASI = (argc >= 17) ? std::stod(argv[16]) : 0.02;
    if (MAX_ROUND < 1) {
        std::cerr << "n_layer (argumen ke-15) minimal 1, diberi " << MAX_ROUND << ".\n";
        return 1;
    }
    // Argumen ke-17 (opsional): learning rate. Dibutuhkan sejak tahap 2 (fine-tuning di
    // atas checkpoint pretraining): lr pretraining 1e-3 terlalu besar untuk menyetel model
    // yang sudah terlatih -- ia menggeser bobot begitu jauh sehingga yang sudah dipelajari
    // ikut terhapus (catastrophic forgetting). Tanpa argumen, perilakunya persis seperti
    // sebelumnya, jadi semua eksperimen lama tetap terulang sama.
    const double LR = (argc >= 18) ? std::stod(argv[17])
                                    : ((resep == "adagrad") ? 0.05 : 0.001);
    // KEDALAMAN AWAL -- argumen ke-20. Default 1 = perilaku lama PERSIS.
    //
    // KENAPA ADA. Sampai 12 Sep 2026 n_layer model baru DIPATOK 1, dan kedalaman cuma
    // bisa dicapai lewat "growing" antar ronde. Akibatnya SETIAP uji kedalaman di proyek
    // ini (sub20_L4, relevansi_L2, kuat_L2, sub_sat) membawa tiga cacat sekaligus:
    //   1. cosine DI-RESTART tiap ronde -- dan restart sudah terbukti MERUGIKAN
    //      (prosa200: 57,6 -> 58,8), jadi kedalaman dihukum oleh mekanismenya sendiri
    //   2. parameter IKUT BERTAMBAH saat blok ditambah, jadi kedalaman tidak pernah
    //      dipisahkan dari ukuran
    //   3. blok kedua dilatih jauh lebih sedikit langkah daripada blok pertama
    // Jadi vonis "kedalaman tidak menolong" sebenarnya menguji "menambah blok di tengah
    // training dengan optimizer di-reset" -- BUKAN kedalaman.
    //
    // Dengan argumen ini model bisa dimulai LANGSUNG di kedalaman N dalam SATU cosine
    // utuh, sehingga lebar bisa ditukar kedalaman pada jumlah parameter yang sama.
    //
    // Pasangkan dengan MAX_ROUND yang SAMA (mis. kedalaman_awal=2, n_layer=2) supaya
    // loop ronde berjalan tepat sekali dan tidak ada blok ditambahkan di tengah jalan.
    // Resep 'adam_cosine' memakai total_langkah_RONDE, jadi jadwalnya tetap utuh.
    //
    // Tidak berpengaruh saat RESUME: di situ cfg.n_layer dibaca dari checkpoint.
    const int KEDALAMAN_AWAL = (argc >= 20) ? std::stoi(argv[19]) : 1;
    // Argumen ke-20 (29 Sep 2026, audit program): "offset_acak".
    // Tanpa ini batas chunk SAMA di setiap epoch (posisi = idx*seq_len): token yang sama selalu
    // mendapat konteks yang sama persis, dan token di awal chunk SELALU tanpa konteks. Dengan
    // offset_acak, tiap epoch menggeser semua batas chunk sebesar 0..seq_len-1 (diambil dari rng
    // SEBELUM shuffle, jadi resume tengah-epoch -- yang memulihkan rng sebelum shuffle -- mendapat
    // offset yang sama). Jumlah chunk dihitung dengan cadangan seq_len-1 token supaya SEMUA offset
    // muat dan jumlah chunk (jadwal cosine, indeks resume) tetap sama tiap epoch.
    // Tanpa argumen = perilaku lama persis (tak ada tarikan rng tambahan).
    const bool OFFSET_ACAK = (argc >= 21) && std::string(argv[20]) == "offset_acak";
    // argv[21] (29 Sep 2026, audit temuan #3; posisi ke-21 sesudah nama exe): BATCH PARALEL = jumlah chunk per langkah
    // optimizer, dihitung SEKALIGUS di GPU. Bawaan 1 = perilaku lama persis. Isi argv[20]
    // dengan "-" kalau tidak memakai offset_acak. Langkah per epoch = ceil(chunk / batch), jadi
    // jadwal cosine & warmup ikut dihitung dalam langkah batch. RESUME wajib memakai batch yang
    // SAMA (file state tidak menyimpannya; batch berbeda menggeser pengelompokan & jadwal).
    const int BATCH_PARALEL = (argc >= 22) ? std::stoi(argv[21]) : 1;
    if (BATCH_PARALEL < 1 || BATCH_PARALEL > 256) {
        std::cerr << "batch paralel (argv[21]) harus 1..256, diberi " << BATCH_PARALEL << ".\n";
        return 1;
    }
    // FLAG sesudah argv[21] (3 Nov 2026, audit cara melatih), urutan bebas, semua bawaan MATI:
    //   init_fanin  : bobot matriks diinisialisasi uniform +/- 1/sqrt(fan_in) (engine/model.hpp INIT_FANIN), bukan
    //                 +/-0,1 tetap. Audit: skala tetap 1,5x terlalu besar di d232 tapi 2,15x di d464 (W_ff2 3,0x lawan
    //                 4,3x) -- model LEBAR mulai lebih timpang. Embedding tak ikut (lookup, bukan matmul). Hanya
    //                 berlaku untuk model BARU (resume memuat bobot dari checkpoint).
    //   clip=<x>    : ambang norma gradien (bawaan 200).
    //   fraksi=<f>  : (26 Des 2026) pakai f bagian data training, diambil rata per blok 1 Mi token (lihat pemuatan data).
    //   norma=rms   : (27 Des 2026, kandidat A2) RMSNorm di semua norma (ln1, ln2, ln_akhir) alih-alih LayerNorm. Model BARU
    //                 dibuat ber-RMSNorm; penandanya ikut tersimpan di checkpoint (engine/model.hpp PENANDA_RMS). Resume wajib
    //                 memakai flag yang SAMA dengan checkpoint-nya (dicek). Tanpa flag = LayerNorm, persis seperti sebelumnya.
    //   ffn=swiglu  : (30 Des 2026, kandidat A3) FFN SwiGLU, silu(x W_g) * (x W_u) lalu W_ff2, alih-alih ReLU. Argumen d_ff
    //                 (ke-11) = lebar F PER CABANG; W_ff1 jadi [d x 2F]. Param setara ReLU ff1424 di d356 = F 948. Penanda
    //                 ikut checkpoint (engine/model.hpp PENANDA_SWIGLU); resume wajib flag yang SAMA (dicek). Tanpa flag = ReLU.
    //   posisi=rope : (30 Des 2026, kandidat A4) RoPE di Q & K tiap head (pasangan bersebelahan, n_rot = d_head genap terbesar,
    //                 basis 10000) MENGGANTIKAN embedding posisi terlatih: emb_posisi tetap di checkpoint tapi NOL & beku.
    //                 Penanda ikut checkpoint (engine/model.hpp PENANDA_ROPE); resume wajib flag yang SAMA (dicek). Tanpa
    //                 flag = embedding posisi terlatih, persis seperti sebelumnya.
    //   opt=muon    : (31 Des 2026, kandidat A5) Muon utk matriks blok (W_q/W_k/W_v/W_o/W_ff1/W_ff2; engine_gpu/gpu_muon.cuh),
    //                 Adam utk sisanya; LR & wd SAMA (skala pembaruan Moonlight). Checkpoint tak berubah (arsitektur sama);
    //                 berkas state ditandai versi 5 + kode optimizer -> resume wajib flag yang SAMA (dicek). Hanya resep adam*.
    //                 Tanpa flag = Adam penuh, persis seperti sebelumnya (berkas state tetap versi 4).
    bool NORMA_RMS = false, FFN_SWIGLU = false, POSISI_ROPE = false, OPT_MUON = false;
    for (int a = 22; a < argc; ++a) {
        const std::string f = argv[a];
        if (f == "init_fanin") INIT_FANIN = true;
        else if (f.rfind("clip=", 0) == 0) g_ambang_clip = std::stod(f.substr(5));
        else if (f.rfind("fraksi=", 0) == 0) {}   // sudah dipakai saat memuat data (lihat FLAG fraksi=<f> di atas)
        else if (f == "norma=rms") NORMA_RMS = true;
        else if (f == "norma=ln") NORMA_RMS = false;
        else if (f == "ffn=swiglu") FFN_SWIGLU = true;
        else if (f == "ffn=relu") FFN_SWIGLU = false;
        else if (f == "posisi=rope") POSISI_ROPE = true;
        else if (f == "posisi=emb") POSISI_ROPE = false;
        else if (f == "opt=muon") OPT_MUON = true;
        else if (f == "opt=adam") OPT_MUON = false;
        else { std::cerr << "flag tak dikenal: " << f << " (init_fanin | clip=<x> | fraksi=<f> | norma=rms|ln | ffn=swiglu|relu | posisi=rope|emb | opt=muon|adam)\n"; return 1; }
    }
    if (OPT_MUON && resep.rfind("adam", 0) != 0) { std::cerr << "opt=muon hanya utk resep adam* (diberi " << resep << ")\n"; return 1; }
    gk_muon = OPT_MUON;
    std::cout << "Init: " << (INIT_FANIN ? "BERSKALA FAN-IN" : "tetap +/-0,1 (bawaan)") << " | ambang clip " << g_ambang_clip
              << " | offset " << (OFFSET_ACAK ? "ACAK per epoch" : "tetap") << " | norma " << (NORMA_RMS ? "RMSNorm" : "LayerNorm")
              << " | ffn " << (FFN_SWIGLU ? "SwiGLU" : "ReLU") << " | posisi " << (POSISI_ROPE ? "RoPE" : "embedding")
              << " | optimizer " << (OPT_MUON ? "Muon (matriks blok) + Adam" : "Adam") << "\n";
    if (KEDALAMAN_AWAL < 1 || KEDALAMAN_AWAL > MAX_ROUND) {
        std::cerr << "kedalaman awal (argumen ke-20) harus antara 1 dan n_layer ("
                   << MAX_ROUND << "), diberi " << KEDALAMAN_AWAL << ".";
        return 1;
    }
    // total langkah optimizer per ronde (BATCH_K=1 -> 1 chunk = 1 langkah)
    // dipakai resep adam_cosine buat posisi dalam jadwal peluruhan.

    ModelConfig cfg{vocab_size, /*n_layer=*/KEDALAMAN_AWAL, D_MODEL, N_HEAD, D_FF, SEQ_LEN};
    ModelTransformer model_cpu;   // cermin sisi host: sumber init RNG, tujuan unduh buat checkpoint & generate
    int ronde_mulai = KEDALAMAN_AWAL;
    // Resume WAJIB dari checkpoint TERAKHIR, bukan yang terbaik: yang terbaik bisa
    // saja berasal dari ronde sebelumnya (arsitektur lebih sedikit block), sehingga
    // melanjutkan dari situ akan mengulang ronde yang sudah dikerjakan.
    // Kalau file _terakhir belum ada (mis. checkpoint lama sebelum A6), jatuh balik
    // ke CHECKPOINT_PATH supaya tetap kompatibel.
    std::string path_resume = CHECKPOINT_PATH_TERAKHIR;
    {
        std::ifstream cek(CHECKPOINT_PATH_TERAKHIR, std::ios::binary);
        if (!cek) path_resume = CHECKPOINT_PATH;
    }
    if (muat_model(path_resume, cfg, model_cpu, rng)) {
        if (cfg.vocab_size != vocab_size) {
            std::cerr << "Checkpoint pakai vocab_size=" << cfg.vocab_size
                       << " tapi vocab sekarang " << vocab_size << " -- gak cocok.\n";
            return 1;
        }
        // Audit 8 Des: blok GPU dibuat dari argumen (D_MODEL/D_FF/SEQ_LEN), bobot dari checkpoint -> keduanya WAJIB sama.
        // Dulu hanya vocab yang dicek; salah ketik d_model saat resume bisa memuat bobot ke bentuk yang salah.
        if (cfg.d_model != D_MODEL || cfg.d_ff != D_FF || cfg.seq_len != SEQ_LEN || cfg.n_head != N_HEAD) {
            std::cerr << "Checkpoint " << path_resume << " berbentuk d_model=" << cfg.d_model << " d_ff=" << cfg.d_ff
                      << " seq_len=" << cfg.seq_len << " n_head=" << cfg.n_head << ", tapi argumen meminta d_model="
                      << D_MODEL << " d_ff=" << D_FF << " seq_len=" << SEQ_LEN << " n_head=" << N_HEAD << " -- gak cocok.\n";
            return 1;
        }
        if (model_cpu.rms != NORMA_RMS) {
            std::cerr << "Checkpoint " << path_resume << " ber-norma " << (model_cpu.rms ? "RMSNorm" : "LayerNorm")
                      << ", tapi flag meminta " << (NORMA_RMS ? "RMSNorm (norma=rms)" : "LayerNorm (tanpa norma=rms)") << " -- gak cocok.\n";
            return 1;
        }
        if (model_cpu.swiglu != FFN_SWIGLU) {
            std::cerr << "Checkpoint " << path_resume << " ber-FFN " << (model_cpu.swiglu ? "SwiGLU" : "ReLU")
                      << ", tapi flag meminta " << (FFN_SWIGLU ? "SwiGLU (ffn=swiglu)" : "ReLU (tanpa ffn=swiglu)") << " -- gak cocok.\n";
            return 1;
        }
        if (model_cpu.rope != POSISI_ROPE) {
            std::cerr << "Checkpoint " << path_resume << " berposisi " << (model_cpu.rope ? "RoPE" : "embedding")
                      << ", tapi flag meminta " << (POSISI_ROPE ? "RoPE (posisi=rope)" : "embedding (tanpa posisi=rope)") << " -- gak cocok.\n";
            return 1;
        }
        ronde_mulai = cfg.n_layer;
        std::cout << "Lanjutin dari checkpoint: " << path_resume << " (ronde " << ronde_mulai << ")\n";
    } else {
        std::cout << "Gak ada checkpoint, mulai model baru dari ronde " << KEDALAMAN_AWAL << " (kedalaman awal " << KEDALAMAN_AWAL << " block).\n";
        model_cpu = buat_model(cfg, rng, FFN_SWIGLU, POSISI_ROPE);
        model_cpu.rms = NORMA_RMS;
    }
    gk_ffn_swiglu = model_cpu.swiglu;   // A3: WAJIB sebelum buat_gpu_block
    gk_rope = model_cpu.rope;           // A4: idem

    GpuModel model_gpu = buat_gpu_model(cfg, BATCH_PARALEL);
    for (size_t l = 0; l < model_cpu.blocks.size(); ++l)
        model_gpu.blocks.push_back(buat_gpu_block(D_MODEL, N_HEAD, D_FF, SEQ_LEN, BATCH_PARALEL));
    gpu_upload_model_from_cpu(model_gpu, model_cpu);

    TensorPtr mask_cpu = buat_causal_mask(SEQ_LEN);  // cuma dipakai generate_teks di sisi host
    int jumlah_chunk = (static_cast<int>(train_tokens.size()) - 1 - (OFFSET_ACAK ? SEQ_LEN - 1 : 0)) / SEQ_LEN;
    std::vector<int> urutan_chunk(jumlah_chunk);
    std::iota(urutan_chunk.begin(), urutan_chunk.end(), 0);
    int jumlah_chunk_val = (static_cast<int>(val_tokens.size()) - 1) / SEQ_LEN;
    std::cout << jumlah_chunk << " chunk training per epoch, " << jumlah_chunk_val << " chunk validasi\n";
    // weight_decay WAJIB ikut dicetak: sekarang dia argumen runtime, jadi tanpa
    // ini log tidak bisa dipakai menelusuri nilai mana yang menghasilkan angka mana.
    // SEMUA knob runtime WAJIB ikut dicetak. Tanpa ini, log dari beberapa run
    // penyetelan tidak bisa dibedakan isinya -- dan itu sudah pernah terjadi
    // (log wd=0,03 tidak bisa dibedakan dari wd=0,01 sampai baris ini ditambah).
    std::cout << "Resep: " << resep << " (lr=" << LR;
    if (resep != "adagrad") std::cout << ", weight_decay=" << WEIGHT_DECAY;
    std::cout << ", epoch/ronde=" << EPOCH_PER_ROUND;
    if (PUNCAK_RONDE_LANJUT != 1.0) std::cout << ", puncak_ronde_lanjut=" << PUNCAK_RONDE_LANJUT;
    std::cout << ", seq_len=" << SEQ_LEN;
    if (!PATH_TRAIN.empty()) std::cout << ", split=EKSPLISIT";
    if (D_MODEL != 96 || D_FF != 384) std::cout << ", d_model=" << D_MODEL << ", d_ff=" << D_FF;
    // Kedalaman SELALU dicetak (tidak cuma kalau bukan default): pelajaran dari
    // jebakan lama di mana binari usang mengabaikan argumen kapasitas tanpa protes
    // dan diam-diam melatih di konfigurasi yang salah. Knob runtime yang tidak
    // tercetak = log yang tidak bisa dibedakan isinya.
    std::cout << ", n_layer=" << MAX_ROUND;
    if (OFFSET_ACAK) std::cout << ", offset_acak";
    if (BATCH_PARALEL > 1) std::cout << ", batch_paralel=" << BATCH_PARALEL;
    if (MAKS_SIKLUS > 1)
        std::cout << ", maks_siklus=" << MAKS_SIKLUS
                   << ", ambang_saturasi=" << (AMBANG_SATURASI * 100.0) << "%";
    std::cout << ")\n\n" << std::flush;

    // ========================================================================
    // RESUME PER-EPOCH.
    //
    // Sebelumnya resume cuma bisa di batas RONDE, karena checkpoint hanya
    // menyimpan bobot dan `ronde_mulai` diturunkan dari cfg.n_layer. Satu ronde
    // di produksi 5-9 jam (n_layer=4 bisa 13 jam), jadi tidak ada titik berhenti
    // aman di dalamnya -- laptop harus menyala nonstop sepanjang itu.
    //
    // File state (`<ckpt>_state.bin`) melengkapi bobot dengan yang kurang:
    //   - momentum Adam (m) & second moment (akum) untuk SEMUA parameter
    //   - global_step (koreksi bias Adam + posisi cosine dalam ronde)
    //   - langkah_total (posisi cosine lintas-ronde untuk resep adam_cosine1)
    //   - val_terbaik/ronde/epoch  <-- SEKALIGUS memperbaiki bug: sebelumnya
    //     val_terbaik selalu direset ke infinity saat resume, sehingga epoch
    //     pertama sesudah resume SELALU dicatat "TERBAIK" dan MENIMPA checkpoint
    //     terbaik dengan model yang lebih buruk.
    //   - keadaan RNG (urutan acak chunk) supaya lanjutannya reprodusibel
    //
    // File ini SENGAJA terpisah dari checkpoint bobot: format bobot tidak berubah,
    // jadi eval_checkpoint/generate dan semua checkpoint lama tetap kompatibel.
    const std::string PATH_STATE = [&] {
        size_t titik = CHECKPOINT_PATH.rfind('.');
        return (titik == std::string::npos) ? CHECKPOINT_PATH + "_state"
                                             : CHECKPOINT_PATH.substr(0, titik) + "_state" + CHECKPOINT_PATH.substr(titik);
    }();
    struct StateLatih {
        int ronde = 0, epoch = 0, global_step = 0, langkah_total = 0;
        int ronde_terbaik = 0, epoch_terbaik = 0;
        int siklus = 1;                       // siklus cosine ke berapa di kedalaman ini
        double val_siklus_lalu = 0.0;         // 0 = belum ada pembanding
        double val_terbaik = std::numeric_limits<double>::infinity();
        std::string rng_state;
        std::vector<double> opt;
        // --- v3: resume di TENGAH epoch ---
        int chunk_selesai = 0;         // >0 = epoch `epoch` BELUM tuntas, lanjut dari sini
        double loss_akum = 0.0;        // akumulasi loss epoch yang sedang berjalan
        long long token_akum = 0;      // akumulasi token epoch yang sedang berjalan
        std::string rng_epoch;         // keadaan RNG SEBELUM shuffle epoch berjalan
        // --- v4 (audit 13 Okt 2026): BOBOT model di dalam state ---
        // Dulu bobot hanya di <ckpt>_terakhir.bin, ditulis SEBELUM state. Proses mati di antara keduanya ->
        // bobot BARU + state LAMA -> resume diam-diam mengulang <= 20.000 chunk dengan momen Adam lama.
        // Satu berkas atomik = bobot, optimizer, dan posisi data selalu dari titik yang sama.
        std::vector<double> bobot;     // kosong = state lama (v2/v3) -> bobot dari _terakhir.bin seperti dulu
        // --- v5 (31 Des 2026, A5): kode optimizer di ekor (0 = Adam, 1 = Muon). Adam tetap menulis v4 (berkas identik
        // dgn sebelumnya); exe lama menolak v5 sebagai "bukan state" -> run Muon tak bisa diam-diam dilanjutkan dgn Adam.
        int optim = 0;
    };
    auto simpan_state_latih = [&](int ronde, int epoch, int gstep, int ltotal,
                                   int r_baik, int e_baik, double v_baik,
                                   int siklus, double v_siklus_lalu,
                                   int chunk_selesai, double loss_akum,
                                   long long token_akum, const std::string& rng_epoch) {
        StateLatih s;
        gpu_unduh_state_optimizer(model_gpu, s.opt);
        std::ostringstream ss; ss << rng;
        std::string rs = ss.str();
        // TULIS ATOMIK. File state ~25-50 MB; kalau proses dibunuh di tengah
        // penulisan, file jadi TERPOTONG dan resume diam-diam mengulang ronde
        // dari awal. Sudah terjadi sekali di uji 30 Agt: run dibunuh 2 detik
        // sesudah baris epoch tercetak, file separuh, dan lanjutannya mengulang
        // Siklus 1 tanpa peringatan apa pun.
        // Dengan tulis-ke-sementara lalu ganti-nama, kematian di tengah penulisan
        // menyisakan state SEBELUMNYA yang utuh -- bukan file rusak.
        const std::string PATH_TMP = PATH_STATE + ".tmp";
        std::ofstream f(PATH_TMP, std::ios::binary);
        if (!f) return;
        const char magic[8] = {'A','L','B','S','T','A','T','E'};
        int versi = OPT_MUON ? 5 : 4;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&versi), sizeof(versi));
        for (int v : {ronde, epoch, gstep, ltotal, r_baik, e_baik, siklus})
            f.write(reinterpret_cast<const char*>(&v), sizeof(v));
        f.write(reinterpret_cast<const char*>(&v_baik), sizeof(v_baik));
        double vsl = std::isinf(v_siklus_lalu) ? 0.0 : v_siklus_lalu;
        f.write(reinterpret_cast<const char*>(&vsl), sizeof(vsl));
        int n_rng = static_cast<int>(rs.size());
        f.write(reinterpret_cast<const char*>(&n_rng), sizeof(n_rng));
        f.write(rs.data(), n_rng);
        long long n_opt = static_cast<long long>(s.opt.size());
        f.write(reinterpret_cast<const char*>(&n_opt), sizeof(n_opt));
        f.write(reinterpret_cast<const char*>(s.opt.data()), sizeof(double) * s.opt.size());
        // Field v3 ditaruh SESUDAH blok opt supaya pembaca v2 tetap bisa membaca file
        // v2 lama tanpa cabang tambahan -- formatnya tumbuh di ekor, bukan di tengah.
        f.write(reinterpret_cast<const char*>(&chunk_selesai), sizeof(chunk_selesai));
        f.write(reinterpret_cast<const char*>(&loss_akum), sizeof(loss_akum));
        f.write(reinterpret_cast<const char*>(&token_akum), sizeof(token_akum));
        int n_re = static_cast<int>(rng_epoch.size());
        f.write(reinterpret_cast<const char*>(&n_re), sizeof(n_re));
        f.write(rng_epoch.data(), n_re);
        // Ekor v4: bobot. Setiap pemanggil sudah mengunduh model GPU ke model_cpu tepat sebelumnya.
        const std::vector<double> bw = ambil_bobot(model_cpu);
        long long n_bw = static_cast<long long>(bw.size());
        f.write(reinterpret_cast<const char*>(&n_bw), sizeof(n_bw));
        f.write(reinterpret_cast<const char*>(bw.data()), sizeof(double) * bw.size());
        if (versi >= 5) { const int kode = OPT_MUON ? 1 : 0; f.write(reinterpret_cast<const char*>(&kode), sizeof(kode)); }
        f.flush();
        bool ok = static_cast<bool>(f);
        f.close();
        if (!ok) { std::remove(PATH_TMP.c_str()); return; }   // gagal tulis -> jangan timpa yang lama
        ganti_atomik(PATH_TMP, PATH_STATE);   // audit 8 Des: dulu remove+rename -> celah state HILANG bila dibunuh
    };
    auto muat_state_latih = [&](StateLatih& s) -> bool {
        std::ifstream f(PATH_STATE, std::ios::binary);
        if (!f) return false;                       // belum ada state -- normal, bukan error
        char magic[8]; int versi = 0;
        f.read(magic, 8);
        if (!f || std::string(magic, 8) != "ALBSTATE") return false;
        f.read(reinterpret_cast<char*>(&versi), sizeof(versi));
        if (versi < 1 || versi > 5) return false;
        if (versi == 1) {
            std::cout << "File state " << PATH_STATE << " format LAMA (v1, sebelum siklus). "
                       << "Ronde ini dimulai dari awal -- hapus file itu untuk membungkam pesan ini." << std::endl;
            return false;
        }
        f.read(reinterpret_cast<char*>(&s.ronde), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.epoch), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.global_step), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.langkah_total), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.ronde_terbaik), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.epoch_terbaik), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.siklus), sizeof(int));
        f.read(reinterpret_cast<char*>(&s.val_terbaik), sizeof(double));
        f.read(reinterpret_cast<char*>(&s.val_siklus_lalu), sizeof(double));
        int n_rng = 0; f.read(reinterpret_cast<char*>(&n_rng), sizeof(n_rng));
        // Batas kewarasan WAJIB: tanpa ini, n_rng/n_opt berisi sampah (file rusak
        // atau bukan file state) langsung dipakai untuk resize() -- alokasi raksasa
        // atau crash, bukan penolakan yang rapi.
        if (!f || n_rng < 0 || n_rng > (1 << 20)) return false;
        s.rng_state.resize(n_rng); f.read(&s.rng_state[0], n_rng);
        long long n_opt = 0; f.read(reinterpret_cast<char*>(&n_opt), sizeof(n_opt));
        if (!f || n_opt < 0 || n_opt > (1LL << 32)) return false;
        s.opt.resize(static_cast<size_t>(n_opt));
        f.read(reinterpret_cast<char*>(s.opt.data()), sizeof(double) * s.opt.size());
        if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(double) * s.opt.size())) {
            std::cerr << "!! File state " << PATH_STATE << " TERPOTONG/RUSAK -- "
                       << "kemungkinan proses dibunuh saat menulisnya." << std::endl
                       << "   Ronde ini akan diulang DARI AWAL -- hentikan sekarang kalau tidak diinginkan."
                       << std::endl << std::flush;
            return false;
        }
        if (versi >= 3) {
            f.read(reinterpret_cast<char*>(&s.chunk_selesai), sizeof(int));
            f.read(reinterpret_cast<char*>(&s.loss_akum), sizeof(double));
            f.read(reinterpret_cast<char*>(&s.token_akum), sizeof(long long));
            int n_re = 0; f.read(reinterpret_cast<char*>(&n_re), sizeof(n_re));
            if (!f || n_re < 0 || n_re > (1 << 20)) return false;
            s.rng_epoch.resize(n_re); f.read(&s.rng_epoch[0], n_re);
            // Ekor v3 tidak boleh separuh: kalau terpotong, offset chunk-nya tidak bisa
            // dipercaya. Jatuh kembali ke perilaku v2 (mulai epoch dari awal) itu AMAN --
            // yang berbahaya justru melanjutkan dari offset yang salah.
            if (!f || s.chunk_selesai < 0) {
                s.chunk_selesai = 0;
                s.loss_akum = 0.0;
                s.token_akum = 0;
                s.rng_epoch.clear();
            }
        }
        if (versi >= 4) {
            long long n_bw = 0; f.read(reinterpret_cast<char*>(&n_bw), sizeof(n_bw));
            if (!f || n_bw <= 0 || n_bw > (1LL << 32)) return false;
            s.bobot.resize(static_cast<size_t>(n_bw));
            f.read(reinterpret_cast<char*>(s.bobot.data()), sizeof(double) * s.bobot.size());
            // State ditulis atomik, jadi ekor terpotong berarti berkas rusak -- tolak, jangan lanjut dari bobot lain.
            if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(double) * s.bobot.size())) return false;
        }
        if (versi >= 5) {
            f.read(reinterpret_cast<char*>(&s.optim), sizeof(int));
            if (!f || s.optim < 0 || s.optim > 1) return false;
        }
        return true;
    };

    // Penghitung LINTAS-RONDE buat resep 'adam_cosine1' -- sengaja dideklarasikan
    // di LUAR loop ronde supaya tidak ikut reset (beda dari global_step di dalam).
    int langkah_total = 0;
    StateLatih state_masuk;
    bool ada_state = muat_state_latih(state_masuk);
    if (ada_state && state_masuk.optim != (OPT_MUON ? 1 : 0)) {   // A5: optimizer state != flag -> tolak, jangan campur
        std::cerr << "File state " << PATH_STATE << " dari optimizer " << (state_masuk.optim ? "Muon (opt=muon)" : "Adam")
                  << ", tapi flag meminta " << (OPT_MUON ? "Muon (opt=muon)" : "Adam (tanpa opt=muon)") << " -- gak cocok.\n";
        return 1;
    }
    // State v4 membawa bobotnya sendiri: pakai itu, bukan _terakhir.bin (yang bisa lebih baru dari state bila proses
    // mati di antara kedua penulisan). Jumlah tak cocok (state dari kedalaman/arsitektur lain) -> perilaku lama.
    if (ada_state && !state_masuk.bobot.empty()) {
        if (state_masuk.ronde == cfg.n_layer && pasang_bobot(model_cpu, state_masuk.bobot)) {
            gpu_upload_model_from_cpu(model_gpu, model_cpu);
            std::cout << "  bobot dipulihkan dari state (" << state_masuk.bobot.size() << " parameter)" << std::endl;
        } else {
            std::cout << "  !! bobot di state tak cocok dengan model ini -- dipakai " << path_resume << std::endl;
        }
    }
    int epoch_lanjut = 0;                 // epoch TERAKHIR yang selesai di siklus yang dilanjutkan
    int siklus_lanjut = 0;                // siklus yang dilanjutkan (0 = tidak melanjutkan)
    int chunk_lanjut = 0;                 // chunk yang sudah selesai di epoch yang TERPUTUS
    double loss_lanjut = 0.0;             // akumulasi loss epoch terputus
    long long token_lanjut = 0;           // akumulasi token epoch terputus
    std::string rng_epoch_lanjut;         // RNG sebelum shuffle epoch terputus
    // DUA bentuk resume yang harus dibedakan. Versi pertama cuma menangani yang
    // pertama, dan akibatnya berhenti TEPAT di akhir siklus membuang seluruh
    // kedalaman itu lalu mengulangnya dari siklus 1 -- tanpa peringatan apa pun.
    //   (a) di TENGAH siklus -> lanjut epoch berikutnya, state optimizer DIPULIHKAN
    //   (b) di BATAS siklus  -> mulai siklus berikutnya, optimizer memang direset
    // siklus==0 = penanda "kedalaman ini sudah tuntas". Bukan resume di dalam
    // kedalaman itu, melainkan lompat ke kedalaman berikutnya.
    if (ada_state && state_masuk.ronde == ronde_mulai && state_masuk.siklus == 0
        && ronde_mulai < MAX_ROUND) {
        langkah_total = state_masuk.langkah_total;
        val_terbaik   = state_masuk.val_terbaik;
        ronde_terbaik = state_masuk.ronde_terbaik;
        epoch_terbaik = state_masuk.epoch_terbaik;
        std::istringstream ss(state_masuk.rng_state); ss >> rng;
        ronde_mulai += 1;
        std::cout << "Kedalaman " << state_masuk.ronde << " sudah tuntas -- lanjut ke kedalaman "
                   << ronde_mulai << " (val terbaik sejauh ini " << std::fixed
                   << std::setprecision(1) << std::exp(val_terbaik) << ")" << std::endl;
        ada_state = false;
    }
    if (ada_state && state_masuk.ronde == ronde_mulai) {
        // `separuh` = epoch `state.epoch` TERPUTUS di tengah, jadi epoch itu diulang dari
        // offsetnya -- bukan epoch berikutnya. Tanpa cabang ini, epoch terakhir yang
        // terputus akan disalahartikan sebagai batas siklus.
        const bool separuh = state_masuk.chunk_selesai > 0;
        bool tengah = separuh || state_masuk.epoch < EPOCH_PER_ROUND;
        bool batas  = !tengah && state_masuk.siklus < MAKS_SIKLUS;
        if (tengah || batas) {
            epoch_lanjut  = tengah ? (separuh ? state_masuk.epoch - 1 : state_masuk.epoch) : 0;
            if (separuh) {
                chunk_lanjut     = state_masuk.chunk_selesai;
                loss_lanjut      = state_masuk.loss_akum;
                token_lanjut     = state_masuk.token_akum;
                rng_epoch_lanjut = state_masuk.rng_epoch;
            }
            siklus_lanjut = tengah ? state_masuk.siklus : state_masuk.siklus + 1;
            langkah_total = state_masuk.langkah_total;
            val_terbaik   = state_masuk.val_terbaik;
            ronde_terbaik = state_masuk.ronde_terbaik;
            epoch_terbaik = state_masuk.epoch_terbaik;
            std::istringstream ss(state_masuk.rng_state); ss >> rng;
            std::cout << "Lanjut: ronde " << state_masuk.ronde << ", siklus " << siklus_lanjut
                       << "/" << MAKS_SIKLUS << ", mulai dari epoch " << (epoch_lanjut + 1)
                       << "/" << EPOCH_PER_ROUND
                       << (chunk_lanjut > 0 ? " chunk " + std::to_string(chunk_lanjut) : "")
                       << " (val terbaik sejauh ini "
                       << std::fixed << std::setprecision(1) << std::exp(val_terbaik) << ")"
                       << std::endl;
        }
    }
    if (ada_state && siklus_lanjut == 0) {
        std::cout << "File state ada tapi tidak bisa dilanjutkan (state: ronde "
                   << state_masuk.ronde << " epoch " << state_masuk.epoch
                   << " siklus " << state_masuk.siklus << ") -- ronde dimulai dari awal."
                   << std::endl;
    }
    // Langkah optimizer per epoch: batch=1 -> jumlah_chunk / BATCH_K (perilaku lama persis);
    // batch paralel -> ceil(jumlah_chunk / batch), batch terakhir boleh tidak penuh.
    const int langkah_per_epoch = (BATCH_PARALEL > 1) ? (jumlah_chunk + BATCH_PARALEL - 1) / BATCH_PARALEL
                                                      : jumlah_chunk / BATCH_K;
    const int total_langkah_seluruh = MAX_ROUND * EPOCH_PER_ROUND * langkah_per_epoch;

    for (int ronde = ronde_mulai; ronde <= MAX_ROUND; ++ronde) {
        if (static_cast<int>(model_gpu.blocks.size()) < ronde) {
            // Tumbuh: block baru + readout direinit. Init nilainya dibikin di sisi
            // CPU pakai rng yang sama persis kayak train.cpp (biar titik awalnya
            // sebanding), lalu di-upload ke GPU.
            model_cpu.blocks.push_back(buat_block(cfg, rng, model_cpu.swiglu));
            // Weight tying: readout yang direinit CUMA ln_akhir + b_out.
            // `emb_karakter` (merangkap proyeksi keluaran) SENGAJA dipertahankan.
            model_cpu.ln_akhir_gamma = buat_tensor(1, D_MODEL, std::vector<double>(D_MODEL, 1.0));
            model_cpu.ln_akhir_beta = buat_tensor(1, D_MODEL, std::vector<double>(D_MODEL, 0.0));
            model_cpu.b_out = buat_tensor(1, vocab_size, std::vector<double>(vocab_size, 0.0));
            cfg.n_layer = ronde;

            model_gpu.blocks.push_back(buat_gpu_block(D_MODEL, N_HEAD, D_FF, SEQ_LEN, BATCH_PARALEL));
            upload_block_from_cpu(model_gpu.blocks.back(), model_cpu.blocks.back());
            gpu_reinit_readout(model_gpu, model_cpu.ln_akhir_gamma, model_cpu.ln_akhir_beta,
                                model_cpu.b_out);
        }
        // train.cpp bikin AdagradState BARU tiap ronde -> state optimizer SEMUA
        // parameter ikut reset di batas ronde. Ditiru di sini.
        //
        // KECUALI kalau kita sedang MELANJUTKAN di tengah ronde ini: di situ state
        // optimizer justru harus DIPULIHKAN, bukan direset. Mereset momentum Adam
        // di tengah ronde bukan sekadar tidak reprodusibel -- ia mengubah dinamika
        // pelatihan tepat di titik sambungan.
        bool lanjut_ronde_ini = (ronde == ronde_mulai && siklus_lanjut > 0);
        // `chunk_lanjut > 0` WAJIB ikut dihitung: saat melanjutkan di TENGAH epoch
        // pertama, epoch_lanjut bernilai 0, sehingga syarat lama gagal dan momentum Adam
        // diam-diam dimulai ulang dari nol -- persis yang diperingatkan komentar di atas.
        // Terukur di uji 1 Sep 2026: loss epoch meleset 1,03% (4,4627 lawan 4,4174
        // referensi) sampai syarat ini diperbaiki.
        bool pulihkan_optimizer = lanjut_ronde_ini && (epoch_lanjut > 0 || chunk_lanjut > 0);
        if (pulihkan_optimizer) {
            if (!gpu_unggah_state_optimizer(model_gpu, state_masuk.opt)) {
                std::cerr << "State optimizer di " << PATH_STATE << " tidak cocok ukurannya "
                           << "dengan model ini -- kemungkinan beda arsitektur. "
                           << "Hapus file itu untuk memulai ronde dari awal.\n";
                return 1;
            }
            std::cout << "  state optimizer " << (OPT_MUON ? "Muon+Adam" : "Adam") << " dipulihkan ("
                       << (gpu_ukuran_state_optimizer(model_gpu) / (1024 * 1024)) << " MB)\n";
        } else {
            gpu_reset_optimizer_state(model_gpu);
        }
        long long total_param = 0;
        for (auto& p : daftar_parameter(model_cpu)) total_param += static_cast<long long>(p->nilai.size());
        std::cout << "=== Ronde " << ronde << "/" << MAX_ROUND << ": " << model_gpu.blocks.size()
                   << " block, " << total_param << " parameter ===\n" << std::flush;

        // ====================================================================
        // SIKLUS: satu jadwal cosine UTUH. Kedalaman baru ditambah kalau siklus
        // terakhir sudah tidak memberi perbaikan berarti -- bukan setelah jumlah
        // epoch tetap seperti sebelumnya.
        //
        // KENAPA BUKAN "SAMPAI OVERFITTING", yang jadi ide awal. Dua alasan, dua-duanya
        // dari data run sub20_L4:
        //   1. Perbaikan val di dalam ronde TIDAK monoton: melambat di epoch 2-3
        //      (-3,4/-4,3%) lalu MENGENCANG di epoch 5-7 (-8,5/-8,6/-8,8%). Pemicu
        //      "val berhenti membaik" akan menyala di epoch 3, tepat SEBELUM fase
        //      paling produktif. Perlambatan itu artefak cosine yang masih panas,
        //      bukan tanda kapasitas habis.
        //   2. Jurang latih/val KONSTAN 1,120 / 1,117 / 1,118 / 1,120 di keempat
        //      ronde -- tidak bergerak ke arah menghafal sama sekali. Menunggu
        //      overfitting berarti menunggu sesuatu yang belum tentu datang.
        // Jadi pemicunya diganti: SATURASI antar-siklus, diukur SESUDAH cosine
        // sempat mencapai titik terdinginnya.
        //
        // CATATAN KEJUJURAN: memori proyek mencatat "cosine tunggal 16 epoch vs
        // 8 epoch + restart cosine 8 epoch = SERI". Jadi siklus tambahan kira-kira
        // setara dengan melatih lebih lama; nilai rancangan ini ada di KRITERIA
        // BERHENTI OTOMATIS-nya, bukan di restart-nya.
        double val_siklus_lalu = std::numeric_limits<double>::infinity();
        int siklus_mulai = lanjut_ronde_ini ? siklus_lanjut : 1;
        if (lanjut_ronde_ini && state_masuk.val_siklus_lalu > 0)
            val_siklus_lalu = state_masuk.val_siklus_lalu;

        for (int siklus = siklus_mulai; siklus <= MAKS_SIKLUS; ++siklus) {
        // Siklus BARU (bukan lanjutan resume) memulai cosine dari awal, jadi state
        // optimizer ikut direset -- pola "warm restart" yang standar.
        if (siklus > siklus_mulai) gpu_reset_optimizer_state(model_gpu);
        // Audit 8 Des 2026: global_step lama HANYA dipakai bila melanjutkan di TENGAH siklus (= pulihkan_optimizer).
        // Dulu dipakai juga saat lanjut tepat di BATAS siklus -> siklus baru memakai global_step akhir siklus lalu, lr
        // cosine terkunci di minimum sepanjang siklus & koreksi bias Adam mati (langkah awal ~3x). Mengenai run
        // prosa200 10 Sep (lanjut di "siklus 2/3, epoch 1/2") -> vonis "restart siklus gagal" TIDAK SAH.
        int global_step = (lanjut_ronde_ini && siklus == siklus_mulai && pulihkan_optimizer) ? state_masuk.global_step : 0;
        const int epoch_mulai = (lanjut_ronde_ini && siklus == siklus_mulai) ? epoch_lanjut + 1 : 1;
        double val_terbaik_siklus = std::numeric_limits<double>::infinity();
        if (MAKS_SIKLUS > 1)
            std::cout << "--- Siklus " << siklus << "/" << MAKS_SIKLUS
                       << " (kedalaman " << ronde << ") ---\n" << std::flush;

        for (int epoch = epoch_mulai; epoch <= EPOCH_PER_ROUND; ++epoch) {
            auto t0 = std::chrono::steady_clock::now();
            int total_langkah_ronde = EPOCH_PER_ROUND * langkah_per_epoch;
            // Ronde 1 selalu memakai lr penuh; ronde berikutnya diskalakan.
            double lr_ronde = (ronde == 1) ? LR : LR * PUNCAK_RONDE_LANJUT;

            // Keadaan RNG direkam SEBELUM shuffle. Itulah yang membuat resume di tengah
            // epoch mungkin: urutan chunk yang sama persis bisa disusun ulang, lalu
            // dilompati sebanyak chunk yang sudah selesai.
            std::string rng_epoch_ini;
            int chunk_awal = 0;
            double loss_awal = 0.0;
            long long token_awal = 0;
            if (chunk_lanjut > 0) {
                rng_epoch_ini = rng_epoch_lanjut;
                std::istringstream ss_re(rng_epoch_ini); ss_re >> rng;
                chunk_awal  = chunk_lanjut;
                loss_awal   = loss_lanjut;
                token_awal  = token_lanjut;
                chunk_lanjut = 0;            // hanya berlaku untuk epoch pertama sesudah resume
                std::cout << "  (melanjutkan epoch " << epoch << " dari chunk " << chunk_awal
                           << "/" << jumlah_chunk << ")" << std::endl;
            } else {
                std::ostringstream ss_re; ss_re << rng;
                rng_epoch_ini = ss_re.str();
            }
            int offset_epoch = 0;
            if (OFFSET_ACAK) {
                offset_epoch = static_cast<int>(rng() % static_cast<unsigned>(SEQ_LEN));
                std::cout << "  (offset chunk epoch " << epoch << ": " << offset_epoch << ")" << std::endl;
            }
            acak_urutan(urutan_chunk, rng);

            // Dipanggil tiap SIMPAN_TIAP_CHUNK chunk. Resume membaca bobot dari STATE (v4, atomik),
            // jadi _terakhir.bin di sini hanya salinan untuk alat lain. (Komentar lama di sini
            // keliru: "bobot dulu, baru state" justru meninggalkan bobot BARU + state LAMA bila
            // proses mati di antara keduanya -- audit 13 Okt 2026.)
            auto simpan_titik = [&](int chunk_selesai, double l_akum, long long t_akum) {
                gpu_download_model_to_cpu(model_gpu, model_cpu);
                simpan_model(CHECKPOINT_PATH_TERAKHIR, cfg, model_cpu);
                simpan_state_latih(ronde, epoch, global_step, langkah_total,
                                    ronde_terbaik, epoch_terbaik, val_terbaik,
                                    siklus, val_siklus_lalu,
                                    chunk_selesai, l_akum, t_akum, rng_epoch_ini);
            };

            double loss_latihan = latih_satu_epoch_gpu(model_gpu, SEQ_LEN, train_tokens, urutan_chunk,
                                                         resep, lr_ronde, global_step, total_langkah_ronde,
                                                         WEIGHT_DECAY, langkah_total, total_langkah_seluruh,
                                                         chunk_awal, loss_awal, token_awal, simpan_titik,
                                                         offset_epoch, BATCH_PARALEL);
            auto t1 = std::chrono::steady_clock::now();
            std::cout << "epoch " << std::setw(2) << epoch << " -> loss latihan=" << std::fixed
                       << std::setprecision(4) << loss_latihan << " (perplexity=" << std::setprecision(1)
                       << std::exp(loss_latihan) << "), " << std::setprecision(1)
                       << std::chrono::duration<double>(t1 - t0).count() << " detik/epoch" << std::flush;

            double loss_validasi = hitung_val_loss_gpu(model_gpu, SEQ_LEN, val_tokens, jumlah_chunk_val, BATCH_PARALEL);
            std::cout << ", loss validasi=" << std::setprecision(4) << loss_validasi
                       << " (perplexity=" << std::setprecision(1) << std::exp(loss_validasi) << ")" << std::endl;

            // Unduh bobot sekali -> dipakai buat contoh teks DAN checkpoint.
            gpu_download_model_to_cpu(model_gpu, model_cpu);
            std::string sample = generate_teks(model_cpu, vocab, mask_cpu, rng, N_HEAD, SEQ_LEN, 60, "Indonesia");
            std::cout << "  contoh: \"" << sample << "\"" << std::endl;
            cetak_norma();

            // A6 -- simpan DUA checkpoint, masing-masing punya tugas berbeda:
            //   CHECKPOINT_PATH        = model TERBAIK (val loss terendah sejauh ini).
            //                            Inilah yang dipakai produksi/generate.
            //   CHECKPOINT_PATH_TERAKHIR = epoch TERAKHIR, buat resume.
            // Dipisah karena keduanya memang beda kebutuhan: resume butuh keadaan
            // paling akhir (termasuk ronde/arsitektur yang sedang berjalan),
            // sementara produksi butuh yang paling bagus. Sebelum ini cuma ada
            // satu file yang ditimpa tiap epoch -- jadi yang tersimpan selalu
            // epoch terakhir, dan kalau model mulai overfit (terbukti terjadi:
            // val terbaik 371,7 di epoch 4 lalu naik ke 376,1 di epoch 5) kualitas
            // terbaiknya terbuang percuma.
            simpan_model(CHECKPOINT_PATH_TERAKHIR, cfg, model_cpu);
            if (loss_validasi < val_terbaik) {
                val_terbaik = loss_validasi;
                ronde_terbaik = ronde;
                epoch_terbaik = epoch;
                simpan_model(CHECKPOINT_PATH, cfg, model_cpu);
                std::cout << "  -> TERBAIK sejauh ini, checkpoint disimpan ("
                           << CHECKPOINT_PATH << ")" << std::endl;
            }
            if (loss_validasi < val_terbaik_siklus) val_terbaik_siklus = loss_validasi;
            // State (v4) tiap epoch membawa bobotnya sendiri, jadi urutan penulisan terhadap
            // _terakhir.bin tak lagi menentukan kebenaran resume (audit 13 Okt 2026).
            simpan_state_latih(ronde, epoch, global_step, langkah_total,
                                ronde_terbaik, epoch_terbaik, val_terbaik,
                                siklus, val_siklus_lalu, 0, 0.0, 0, "");
        }
        lanjut_ronde_ini = false;   // resume cuma berlaku untuk siklus pertama

        // --- saturasi? bandingkan siklus ini dengan siklus SEBELUMNYA di kedalaman sama ---
        double ppl_kini = std::exp(val_terbaik_siklus);
        if (std::isinf(val_siklus_lalu)) {
            std::cout << "  siklus " << siklus << " selesai: ppl " << std::fixed
                       << std::setprecision(1) << ppl_kini
                       << " (belum ada pembanding, lanjut siklus berikutnya)\n" << std::flush;
        } else {
            double ppl_lalu = std::exp(val_siklus_lalu);
            double perbaikan = (ppl_lalu - ppl_kini) / ppl_lalu;
            std::cout << "  siklus " << siklus << " selesai: ppl " << std::fixed
                       << std::setprecision(1) << ppl_lalu << " -> " << ppl_kini
                       << " (" << std::setprecision(2) << (perbaikan * 100.0) << "%)";
            if (perbaikan < AMBANG_SATURASI) {
                std::cout << " -> di bawah ambang " << (AMBANG_SATURASI * 100.0)
                           << "%, kedalaman " << ronde << " SUDAH JENUH\n" << std::flush;
                // Tulis state dengan PENANDA siklus=0 = "kedalaman ini tuntas". Tanpa ini,
                // berhenti tepat di celah antara vonis jenuh dan epoch pertama kedalaman
                // berikutnya membuat resume mengulang satu siklus di kedalaman yang SUDAH
                // selesai -- terjadi di run sub_sat, ongkosnya 8 epoch (~2 jam) sia-sia.
                simpan_state_latih(ronde, EPOCH_PER_ROUND, global_step, langkah_total,
                                    ronde_terbaik, epoch_terbaik, val_terbaik, 0, 0.0,
                                    0, 0.0, 0, "");
                val_siklus_lalu = std::numeric_limits<double>::infinity();
                break;                      // tumbuhkan blok
            }
            std::cout << " -> masih membaik, siklus lagi\n" << std::flush;
        }
        val_siklus_lalu = val_terbaik_siklus;
        if (siklus == MAKS_SIKLUS) {
            std::cout << "  batas " << MAKS_SIKLUS << " siklus tercapai di kedalaman "
                       << ronde << " -- lanjut menumbuhkan blok\n" << std::flush;
            val_siklus_lalu = std::numeric_limits<double>::infinity();
        }
        }   // siklus
    }

    std::cout << "\n=== Selesai ===\n";
    if (epoch_terbaik > 0) {
        std::cout << "Model TERBAIK: ronde " << ronde_terbaik << " epoch " << epoch_terbaik
                   << ", loss validasi=" << std::fixed << std::setprecision(4) << val_terbaik
                   << " (perplexity=" << std::setprecision(1) << std::exp(val_terbaik) << ")\n"
                   << "  tersimpan di : " << CHECKPOINT_PATH << "\n"
                   << "  epoch terakhir: " << CHECKPOINT_PATH_TERAKHIR << " (buat resume)\n";
    }
    return 0;
}
