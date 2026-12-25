// generate_konteks (17 Nov 2026, uji bicara pilot C): generate_ringan + argumen ke-9 opsional [konteks].
//   generate_konteks [prompt] [token] [ckpt] [vocab] [suhu] [top_p] [seed] [f32|f64|q] [konteks]
// Bila ada & tak kosong: buffer = encode(konteks + "\r\n") + encode(prompt) -- tiap bagian ditokenisasi TERPISAH,
// persis buat_sft_konteks.exe saat training. Tanpa argumen ke-9 = generate_ringan byte demi byte (diverifikasi).
// Keluaran: kepala sama, lalu decode(buffer) -- yang diawali konteks CRLF bila konteks dipakai.
//
// 25 Des 2026: dulu SALINAN penuh generate_ringan.cpp (selisihnya hanya blok konteks di atas). Kini sumbernya SATU:
// berkas ini menyalakan GENERATE_KONTEKS lalu menyertakan generate_ringan.cpp, jadi perbaikan (mode q, kali_mm) tidak
// bisa lagi tertinggal di salah satu salinan. Diverifikasi: teks identik dgn exe salinan lama (lihat HASIL_EKSPERIMEN).
#define GENERATE_KONTEKS 1
#include "generate_ringan.cpp"
