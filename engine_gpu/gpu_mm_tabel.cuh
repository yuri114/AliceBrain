// TABEL MATMUL PAKET 4 (calon) -- DITULIS OLEH ALAT engine_gpu/sapu_mm.cu, jangan disunting tangan.
// Dipakai hanya bila dibangun dgn -DGK_MM_TABEL, dan hanya di GPU yang namanya & jumlah SM-nya sama dgn di bawah.
// Isi awal: kosong (semua bentuk memakai heuristik).
#pragma once
#define GK_TABEL_GPU_NAMA ""
#define GK_TABEL_GPU_SM 0
struct GkTabelMM { int m, n, K, batch; signed char ta, tb, seg, k, S; };
// ta = operand A ber-stride 1 di sumbu K (pola "A"), tb = operand B ber-stride 1 di sumbu N (pola "B"), seg = K bersegmen.
static const GkTabelMM GK_TABEL_MM[] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0}   // penutup
};
