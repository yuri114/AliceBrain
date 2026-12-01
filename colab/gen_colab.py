"""Pembangkit korpus AliceBrain di Google Colab (vLLM). Ditanam ke notebook oleh buat_notebook.py.

Dijalankan SATU MODEL PER PROSES (GPU bersih di antara model):
    python gen_colab.py --model <hf_id> --nama <pendek> --keluar <folder Drive>
                        --n-dialog 40 --n-makna 6 --seed 1

Keluaran (ditulis BERTAHAP, aman bila Colab terputus -- jalankan ulang, yang sudah ada dilewati):
    <nama>_dialog.jsonl   satu percakapan per baris {"topik","situasi","ragam","giliran":[...]}
    <nama>_makna.tsv      kategori  S  P  K  K2
    <nama>_stat.json      token keluaran, detik, token/detik

SEMUA eksekusi ada di main() di balik `if __name__ == "__main__"`. vLLM memulai proses pekerja
dengan metode SPAWN begitu CUDA sudah tersentuh (kita memeriksa kemampuan GPU untuk FP8), dan
spawn MENGIMPOR ULANG skrip ini. Versi pertama berkas ini menaruh kode di tingkat atas -> model
dimuat dua kali -> "An attempt has been made to start a new process before the current process
has finished its bootstrapping phase" (pilot Colab 27 Sep).
"""
import argparse
import json
import os
import random
import re
import time

import benih  # ditulis notebook: DIALOG (pasangan), MAKNA (baris tsv), TOPIK, SITUASI, ATURAN_MAKNA


def obrolan(teks):
    return [{"role": "user", "content": teks}]   # Gemma tak punya peran system


# ------------------------------------------------------------------ DIALOG
def prompt_dialog(rnd, topik, situasi, ragam):
    contoh = rnd.sample(benih.DIALOG, 8)
    c = "\n".join("A: %s\nB: %s" % (q, r) for q, r in contoh)
    return ("Tulis SATU percakapan sehari-hari dalam bahasa Indonesia antara dua orang, A dan B.\n"
            "Topik: %s. Situasi: %s. Ragam bahasa: %s.\n"
            "Aturan:\n"
            "- 6 sampai 10 giliran, bergantian A lalu B.\n"
            "- Setiap giliran HARUS benar-benar menanggapi ucapan tepat sebelumnya: menjawab "
            "pertanyaannya, bereaksi, atau menyambung topiknya. Jangan melompat ke hal yang tak berhubungan.\n"
            "- Kalimat pendek dan wajar seperti obrolan nyata (umumnya 4-20 kata per giliran).\n"
            "- Isi harus masuk akal dan konsisten (angka, nama, fakta tidak berubah di tengah).\n"
            "- Hanya baris 'A: ...' dan 'B: ...'. Tanpa judul, narasi, tanda kurung, emoji, atau penjelasan.\n\n"
            "Contoh gaya balasan (pasangan lepas, bukan satu percakapan):\n%s\n\n"
            "Sekarang tulis percakapannya:" % (topik, situasi, ragam, c))


# ------------------------------------------------------------------ DIALOG RAGAM (19 Nov 2026)
# Pilot ragam: korpus k1-k5 seragam GAYA (satu generator, satu kerangka). Kerangka ini memvariasikan siapa yang
# bicara, hubungan, jenis obrolan, panjang & gaya bahasa -- dan SENGAJA tanpa contoh gaya dari benih (contoh menarik
# keluaran ke gaya korpus lama). Hanya dipakai dengan --gaya 1; tanpa flag itu prompt_dialog lama dipakai persis.
PENUTUR = ["dua remaja SMP", "dua mahasiswa", "dua pekerja kantoran", "ibu dan anaknya yang sudah dewasa",
           "ayah dan anak remajanya", "kakek dan cucunya", "dua tetangga ibu rumah tangga", "pedagang dan pembeli",
           "dua sahabat lama", "pasangan suami istri", "dua rekan kerja yang belum akrab", "kakak dan adik",
           "dua orang asing yang baru kenal", "guru dan muridnya", "dua pengemudi ojek daring", "pemilik kos dan anak kos"]
JENIS = ["saling bercanda dan menggoda", "satu orang curhat, yang lain mendengarkan dan menanggapi",
         "berbeda pendapat lalu berdebat ringan", "tawar-menawar", "merencanakan sesuatu dengan rinci",
         "satu orang menjelaskan sesuatu yang tidak diketahui yang lain", "bergosip", "saling menyalahkan lalu berbaikan",
         "satu orang minta tolong, yang lain awalnya ragu", "bernostalgia", "berbagi kabar mengejutkan",
         "mengobrol santai tanpa tujuan jelas"]
GAYA = ["bahasa gaul Jakarta (gue/lo, banget, sih, dong)", "santai sopan (aku/kamu)", "baku dan sopan (saya/Anda)",
        "santai dengan sedikit kosakata daerah Jawa", "santai dengan sedikit kosakata daerah Sunda",
        "santai dengan sedikit logat Medan", "campuran: satu orang santai, satu orang lebih sopan"]
PANJANG = ["sangat singkat (umumnya 2-8 kata per giliran)", "sedang (umumnya 6-15 kata per giliran)",
           "bervariasi: ada giliran sangat singkat, ada yang 2-3 kalimat"]


def prompt_dialog_gaya(rnd, topik, situasi, ragam):
    p, j, g, n = rnd.choice(PENUTUR), rnd.choice(JENIS), rnd.choice(GAYA), rnd.choice(PANJANG)
    m = rnd.randint(4, 12)
    return ("Tulis SATU percakapan dalam bahasa Indonesia antara %s, dengan label A dan B.\n"
            "Topik: %s. Jenis obrolan: %s. Gaya bahasa: %s. Panjang giliran: %s.\n"
            "Aturan:\n"
            "- Tepat %d giliran, bergantian A lalu B.\n"
            "- Setiap giliran HARUS menanggapi ucapan tepat sebelumnya, tapi boleh dengan cara yang tidak terduga: "
            "bertanya balik, tidak setuju, salah paham lalu diluruskan, bercanda, atau mengubah arah obrolan secara wajar.\n"
            "- Buat terdengar seperti orang sungguhan, bukan contoh di buku pelajaran: hindari pembuka klise yang sama, "
            "hindari kalimat yang terlalu rapi, dan biarkan kepribadian masing-masing terasa.\n"
            "- Isi harus masuk akal dan konsisten (angka, nama, fakta tidak berubah di tengah).\n"
            "- Hanya baris 'A: ...' dan 'B: ...'. Tanpa judul, narasi, tanda kurung, emoji, atau penjelasan.\n\n"
            "Sekarang tulis percakapannya:" % (p, topik, j, g, n, m)), {"penutur": p, "jenis": j, "gaya": g, "panjang": n}


def urai_dialog(teks):
    giliran = []
    for b in teks.split("\n"):
        # label boleh bertanda tebal Markdown: "**A:**", "**A**:", "A:" -- tanda "**" tak ikut ke isi
        m = re.match(r"\s*\**\s*([AB])\s*\**\s*:\s*\**\s*(.+)", b)
        if m:
            isi = m.group(2).strip().strip('"').strip("*").strip()
            if isi:
                giliran.append((m.group(1), isi))
    # buang bila tak bergantian atau terlalu pendek
    if len(giliran) < 4 or any(giliran[i][0] == giliran[i + 1][0] for i in range(len(giliran) - 1)):
        return None
    # buang bila ada aksara non-Latin (pilot: Qwen menyisipkan huruf Tionghoa ke tengah kalimat)
    if any(NON_LATIN.search(g) for _, g in giliran):
        return None
    return [g for _, g in giliran]


# Latin + tanda baca umum + simbol mata uang/angka; di luar itu (CJK, Arab, Kiril, dst.) ditolak
NON_LATIN = re.compile(r"[^\u0000-ɏ -⁯₠-⃏]")


# ------------------------------------------------------------------ MAKNA
def prompt_makna(rnd, topik):
    contoh = [r for k in ("negasi", "kuantor", "banding", "peran")
              for r in rnd.sample([x for x in benih.MAKNA if x.startswith(k + "\t")], 2)]
    return (benih.ATURAN_MAKNA + "\n\nContoh (JANGAN disalin):\nkategori\tS\tP\tK\tK2\n" +
            "\n".join(contoh) +
            "\n\nTulis TEPAT 16 butir baru (4 negasi, 4 kuantor, 4 banding, 4 peran) bertopik '%s'. "
            "Keluarkan HANYA baris TSV (5 kolom dipisah TAB), tanpa baris judul, tanpa penjelasan." % topik)


def urai_makna(teks):
    out = []
    for b in teks.split("\n"):
        x = [s.strip() for s in b.strip().strip("|").split("\t")]
        if len(x) == 5 and x[0].lower() in ("negasi", "kuantor", "banding", "peran") and all(x[1:]):
            out.append("\t".join([x[0].lower()] + x[1:]))
    return out


# ------------------------------------------------------------------ SFT ALICE (30 Sep 2026)
# Pasangan LEPAS (pesan pengguna -> balasan Alice), bukan percakapan: SFT AliceBrain melatih tepat
# satu pesan di posisi 0 -> balasan. Satu panggilan = 10 pasangan satu kategori (benih.KATEGORI_SFT).
PERSONA = ("Alice adalah teman ngobrol virtual yang ramah, perhatian, dan santai. Ia membalas singkat seperti "
           "teman dekat di chat: langsung menanggapi isi pesan, ikut senang atau prihatin sesuai suasana, "
           "menjawab pertanyaan dengan jelas, dan kadang balik bertanya.")


def prompt_sft(rnd, kategori, keterangan, topik):
    contoh = rnd.sample([c for c in benih.SFT_CONTOH if c[0] == kategori], 2) + \
             rnd.sample([c for c in benih.SFT_CONTOH if c[0] != kategori], 2)
    c = "\n".join("Pengguna: %s\nAlice: %s" % (p, b) for _, p, b in contoh)
    return ("%s\n\nTulis 10 pasangan LEPAS (tidak saling berhubungan) berupa pesan pengguna ke Alice dan "
            "balasan Alice, dalam bahasa Indonesia sehari-hari.\n"
            "Jenis pesan pengguna: %s.\n"
            "Singgung topik ini di beberapa pasangan (boleh juga topik lain yang wajar): %s.\n"
            "Aturan:\n"
            "- Pesan pengguna 3-20 kata, beragam gaya (aku/gue, ada yang menyapa 'Alice', ada yang tidak).\n"
            "- Balasan Alice 4-25 kata dan HARUS benar-benar menanggapi pesan itu: jawab pertanyaannya, "
            "beri saran atau pendapat yang konkret, atau bereaksi dengan emosi yang TEPAT (kabar buruk -> prihatin, "
            "kabar baik -> ikut senang, sapaan -> balas sapaan, pamit -> balas pamit).\n"
            "- Jangan memulai semua balasan dengan kata yang sama; hindari balasan umum yang cocok untuk pesan apa pun.\n"
            "- Tiap pasangan tepat dua baris: 'Pengguna: ...' lalu 'Alice: ...'. Tanpa nomor, judul, emoji, "
            "tanda kurung, atau penjelasan.\n\n"
            "Contoh gaya:\n%s\n\n"
            "Sekarang tulis 10 pasangan:" % (PERSONA, keterangan, topik, c))


def urai_sft(teks):
    out, pesan = [], None
    for b in teks.split("\n"):
        m = re.match(r"\s*\**\s*(Pengguna|Alice)\s*\**\s*:\s*\**\s*(.+)", b)
        if not m:
            continue
        isi = m.group(2).strip().strip('"').strip("*").strip()
        if not isi or NON_LATIN.search(isi):
            pesan = None
            continue
        if m.group(1) == "Pengguna":
            pesan = isi
        elif pesan is not None:
            out.append([pesan, isi])
            pesan = None
    return out


# ------------------------------------------------------------------ FAKTA BERPARAFRASE (10 Nov 2026)
# Uji dosis 9 Nov: model 9 jt bisa mengingat fakta di pertanyaan baru kalau fakta itu dilatih lewat BANYAK parafrase. Satu
# panggilan = 5 fakta satu subjek (benih.TOPIK_FAKTA), tiap fakta = 1 jawaban + kata kunci + 6 pertanyaan berbeda.
CONTOH_FAKTA = ("JAWAB: Karena bahannya masih kaku, jadi terus bergesekan dengan kulit kaki.\n"
                "KUNCI: bergesekan\n"
                "T: Kenapa sepatu baru suka bikin lecet?\n"
                "T: Pakai sepatu baru kok kaki jadi luka?\n"
                "T: Lecet gara-gara sepatu baru itu sebabnya apa?\n"
                "T: Sepatu yang masih baru kok bikin kaki perih?\n"
                "T: Apa yang bikin sepatu baru melukai kaki?\n"
                "T: Kaki lecet tiap pakai sepatu baru, kenapa ya?\n\n"
                "JAWAB: Kaca lebih padat daripada plastik, jadi ukuran sama pun bobotnya lebih besar.\n"
                "KUNCI: padat\n"
                "T: Kenapa piring kaca lebih berat dari piring plastik?\n"
                "T: Piring kaca kok berat banget dibanding yang plastik?\n"
                "T: Apa yang bikin barang kaca lebih berat?\n"
                "T: Gelas kaca sama gelas plastik kok beratnya beda?\n"
                "T: Kaca itu berat kenapa sih?\n"
                "T: Ukurannya sama, kok yang kaca lebih berat?")


def prompt_fakta(topik):
    return ("Kamu menulis data latih untuk model bahasa Indonesia kecil yang sedang belajar PENGETAHUAN UMUM. Mutu lebih penting "
            "daripada jumlah: tulis hanya fakta yang BENAR dan sudah pasti.\n\n"
            "Subjek: %s.\n\n"
            "Tulis TEPAT 5 fakta tentang subjek itu. Tiap fakta menjawab satu pertanyaan 'kenapa' atau 'bagaimana' yang biasa "
            "ditanyakan orang dalam obrolan sehari-hari.\n"
            "Untuk tiap fakta:\n"
            "- JAWAB: penjelasan sebabnya, 8-25 kata, gaya ngobrol santai tapi jelas dan benar. Langsung ke sebab, tanpa basa-basi.\n"
            "- KUNCI: 1-2 kata terpenting dari penjelasan itu (harus muncul persis di JAWAB).\n"
            "- Lalu 6 baris 'T:' berisi pertanyaan BERBEDA yang semuanya dijawab oleh JAWAB yang sama: beda susunan kata dan beda "
            "kata tanya (kenapa, kok, gimana, apa yang bikin, buat apa), sebagian santai seperti chat (nggak, kok, sih), 4-15 kata.\n"
            "Aturan:\n"
            "- JAWAB harus benar-benar menjawab keenam pertanyaannya dengan SEBAB yang spesifik. Jangan mengulang isi pertanyaan "
            "(buruk: 'Karena buahnya masih segar') dan jangan menjawab terlalu umum (buruk: 'Karena kondisinya pas', 'Karena "
            "arus listrik mengalir').\n"
            "- Keenam pertanyaan menanyakan HAL YANG SAMA PERSIS dengan kata berbeda; jangan menyisipkan pertanyaan lain yang "
            "jawabannya beda.\n"
            "- 5 fakta harus membahas hal yang berbeda-beda; pertanyaan satu fakta tidak boleh mirip pertanyaan fakta lain.\n"
            "- Jangan menulis angka, tanggal, nama tokoh, atau hal yang kamu ragukan; jangan menulis mitos atau saran medis berisiko.\n"
            "- Pisahkan fakta dengan satu baris kosong; tanpa nomor, judul, emoji, atau penjelasan lain.\n\n"
            "Contoh format (subjek lain, JANGAN disalin):\n%s\n\n"
            "Sekarang tulis 5 fakta tentang: %s" % (topik, CONTOH_FAKTA, topik))


def urai_fakta(teks):
    out = []
    for blok in re.split(r"\n\s*\n", teks):
        jawab, kunci, tanya = None, None, []
        for b in blok.split("\n"):
            m = re.match(r"\s*\**\s*(JAWAB|KUNCI|T)\s*\**\s*:\s*\**\s*(.+)", b)
            if not m:
                continue
            isi = m.group(2).replace("**", "").strip().strip('"').strip("*").strip()
            if not isi or NON_LATIN.search(isi):
                continue
            if m.group(1) == "JAWAB":
                jawab = isi
            elif m.group(1) == "KUNCI":
                kunci = isi
            else:
                tanya.append(isi)
        tanya = list(dict.fromkeys(tanya))
        if jawab and kunci and kunci.lower() in jawab.lower() and len(tanya) >= 4 and 6 <= len(jawab.split()) <= 30:
            out.append({"jawab": jawab, "kunci": kunci, "tanya": tanya[:6]})
    return out


def sudah_ada(path):
    return sum(1 for _ in open(path, encoding="utf-8")) if os.path.exists(path) else 0


# ------------------------------------------------------------------ JALANKAN
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--nama", required=True)
    p.add_argument("--keluar", required=True)
    p.add_argument("--n-dialog", type=int, default=40)      # jumlah percakapan
    p.add_argument("--n-makna", type=int, default=6)        # jumlah panggilan x 16 butir
    p.add_argument("--n-sft", type=int, default=0)          # jumlah panggilan x 10 pasangan (SFT Alice)
    p.add_argument("--n-fakta", type=int, default=0)        # jumlah panggilan x 5 fakta berparafrase (10 Nov 2026)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fp8", type=int, default=-1)           # -1 = otomatis (GPU Ada/Hopper)
    p.add_argument("--batch", type=int, default=64)         # permintaan per putaran vLLM
    # Tahap 5 (15 Okt): tahap 1-4 hanya 358 token/dtk di L4 -- cache KV bf16 Gemma2-9B cuma muat ~30 urutan sekaligus.
    # KV fp8 = 2x urutan per GB; 0 = perilaku lama persis.
    p.add_argument("--kv-fp8", type=int, default=0)
    p.add_argument("--mem", type=float, default=0.90)       # gpu_memory_utilization
    # Pilot ragam (19 Nov): semua default = perilaku lama persis.
    p.add_argument("--gaya", type=int, default=0)           # 1 = kerangka prompt ragam (prompt_dialog_gaya)
    p.add_argument("--no-think", type=int, default=0)       # 1 = Qwen3: chat_template_kwargs enable_thinking=False
    p.add_argument("--tanpa-gambar", type=int, default=0)   # 1 = Gemma 3 multimodal: limit_mm_per_prompt image 0
    a = p.parse_args()
    os.makedirs(a.keluar, exist_ok=True)

    import torch
    from vllm import LLM, SamplingParams

    cap = torch.cuda.get_device_capability()
    fp8 = (cap >= (8, 9)) if a.fp8 < 0 else bool(a.fp8)
    print("GPU:", torch.cuda.get_device_name(), "| FP8:", fp8, flush=True)
    opsi = dict(model=a.model, dtype="bfloat16", quantization="fp8" if fp8 else None,
                max_model_len=4096, gpu_memory_utilization=a.mem, seed=a.seed)
    if a.kv_fp8:
        opsi["kv_cache_dtype"] = "fp8"
    if a.tanpa_gambar:
        opsi["limit_mm_per_prompt"] = {"image": 0}
    print("vLLM:", {k: v for k, v in opsi.items() if k != "model"}, flush=True)
    llm = LLM(**opsi)
    kw_chat = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
    f_dialog = os.path.join(a.keluar, a.nama + "_dialog.jsonl")
    f_makna = os.path.join(a.keluar, a.nama + "_makna.tsv")
    ada_d, ada_m = sudah_ada(f_dialog), sudah_ada(f_makna)
    # Benih acak DIGESER sesuai yang sudah tersimpan: dilanjutkan sesudah terputus tidak boleh
    # mengulang urutan topik/contoh yang sama (versi pilot memakai benih tetap -> duplikat).
    rnd = random.Random(a.seed * 1000003 + ada_d * 7919 + ada_m)
    if ada_d or ada_m:
        print("MELANJUTKAN: %d percakapan & %d butir makna sudah ada" % (ada_d, ada_m), flush=True)

    stat = {"model": a.model, "token_keluar": 0, "detik": 0.0}
    if a.kv_fp8 or a.batch != 64 or a.mem != 0.90:
        stat.update({"kv_fp8": a.kv_fp8, "batch": a.batch, "mem": a.mem})
    # seed sampling None = acak per permintaan (seed tetap untuk semua permintaan menyempitkan ragam)
    sp_dialog = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=700)
    sp_makna = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1600)

    sisa = a.n_dialog - ada_d
    while sisa > 0:
        n = min(a.batch, sisa)
        meta = [(rnd.choice(benih.TOPIK), rnd.choice(benih.SITUASI), rnd.choice(["santai", "baku", "santai"]))
                for _ in range(n)]
        if a.gaya:
            pg = [prompt_dialog_gaya(rnd, *m) for m in meta]
            prompts, ekstra = [x[0] for x in pg], [x[1] for x in pg]
        else:
            prompts, ekstra = [prompt_dialog(rnd, *m) for m in meta], [None] * n
        t0 = time.time()
        hasil = llm.chat([obrolan(x) for x in prompts], sp_dialog, use_tqdm=False, **kw_chat)
        stat["detik"] += time.time() - t0
        with open(f_dialog, "a", encoding="utf-8") as f:
            for m, e, h in zip(meta, ekstra, hasil):
                stat["token_keluar"] += len(h.outputs[0].token_ids)
                g = urai_dialog(h.outputs[0].text)
                if g:
                    rec = {"topik": m[0], "situasi": m[1], "ragam": m[2], "giliran": g}
                    if e:
                        rec["gaya"] = e
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # target = jumlah percakapan TERSIMPAN (yang lolos urai), bukan jumlah permintaan
        sisa_baru = a.n_dialog - sudah_ada(f_dialog)
        if sisa_baru >= sisa:                  # satu putaran penuh tanpa hasil -> berhenti, jangan berputar
            raise SystemExit("BERHENTI: satu putaran %d permintaan tak menghasilkan percakapan sah" % n)
        sisa = sisa_baru
        print("  dialog: %d tersimpan, %d lagi | %.0f token/dtk" % (
            sudah_ada(f_dialog), max(0, sisa), stat["token_keluar"] / max(1e-9, stat["detik"])), flush=True)

    selesai = ada_m // 12        # perkiraan kasar panggilan yang sudah jalan
    sisa = max(0, a.n_makna - selesai)
    while sisa > 0:
        n = min(a.batch, sisa)
        topik = [rnd.choice(benih.TOPIK) for _ in range(n)]
        t0 = time.time()
        hasil = llm.chat([obrolan(prompt_makna(rnd, t)) for t in topik], sp_makna, use_tqdm=False)
        stat["detik"] += time.time() - t0
        with open(f_makna, "a", encoding="utf-8") as f:
            for h in hasil:
                stat["token_keluar"] += len(h.outputs[0].token_ids)
                for baris in urai_makna(h.outputs[0].text):
                    f.write(baris + "\n")
        sisa -= n
        print("  makna: %d panggilan lagi" % max(0, sisa), flush=True)

    # SFT: satu baris per PANGGILAN {"kategori","topik","pasangan":[[pesan,balasan],...]} -> jumlah baris
    # = panggilan tersimpan, jadi melanjutkan sesudah terputus cukup menghitung baris.
    f_sft = os.path.join(a.keluar, a.nama + "_sft.jsonl")
    ada_s = sudah_ada(f_sft)
    rnd_s = random.Random(a.seed * 1000033 + ada_s * 7907)
    sp_sft = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=900)
    sisa = a.n_sft - ada_s
    if ada_s and sisa > 0:
        print("MELANJUTKAN SFT: %d panggilan sudah ada" % ada_s, flush=True)
    while sisa > 0:
        n = min(a.batch, sisa)
        meta = [(rnd_s.choice(benih.KATEGORI_SFT), rnd_s.choice(benih.TOPIK)) for _ in range(n)]
        t0 = time.time()
        hasil = llm.chat([obrolan(prompt_sft(rnd_s, k[0], k[1], t)) for k, t in meta], sp_sft, use_tqdm=False)
        stat["detik"] += time.time() - t0
        n_pas = 0
        with open(f_sft, "a", encoding="utf-8") as f:
            for (k, t), h in zip(meta, hasil):
                stat["token_keluar"] += len(h.outputs[0].token_ids)
                ps = urai_sft(h.outputs[0].text)
                if len(ps) >= 5:
                    n_pas += len(ps)
                    f.write(json.dumps({"kategori": k[0], "topik": t, "pasangan": ps}, ensure_ascii=False) + "\n")
        sisa_baru = a.n_sft - sudah_ada(f_sft)
        if sisa_baru >= sisa:
            raise SystemExit("BERHENTI: satu putaran %d permintaan SFT tak menghasilkan apa pun" % n)
        sisa = sisa_baru
        print("  sft: %d panggilan tersimpan (+%d pasangan), %d lagi | %.0f token/dtk" % (
            sudah_ada(f_sft), n_pas, max(0, sisa), stat["token_keluar"] / max(1e-9, stat["detik"])), flush=True)

    # FAKTA: satu baris per PANGGILAN {"topik","fakta":[{"jawab","kunci","tanya":[...]}, ...]}; lanjut = hitung baris.
    f_fakta = os.path.join(a.keluar, a.nama + "_fakta.jsonl")
    ada_f = sudah_ada(f_fakta)
    rnd_f = random.Random(a.seed * 1000037 + ada_f * 7901)
    sp_fakta = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1400)
    sisa = a.n_fakta - ada_f
    if ada_f and sisa > 0:
        print("MELANJUTKAN FAKTA: %d panggilan sudah ada" % ada_f, flush=True)
    while sisa > 0:
        n = min(a.batch, sisa)
        topik = [rnd_f.choice(benih.TOPIK_FAKTA) for _ in range(n)]
        t0 = time.time()
        hasil = llm.chat([obrolan(prompt_fakta(t)) for t in topik], sp_fakta, use_tqdm=False)
        stat["detik"] += time.time() - t0
        n_f = 0
        with open(f_fakta, "a", encoding="utf-8") as f:
            for t, h in zip(topik, hasil):
                stat["token_keluar"] += len(h.outputs[0].token_ids)
                fs = urai_fakta(h.outputs[0].text)
                if len(fs) >= 3:
                    n_f += len(fs)
                    f.write(json.dumps({"topik": t, "fakta": fs}, ensure_ascii=False) + "\n")
        sisa_baru = a.n_fakta - sudah_ada(f_fakta)
        if sisa_baru >= sisa:
            raise SystemExit("BERHENTI: satu putaran %d permintaan FAKTA tak menghasilkan apa pun" % n)
        sisa = sisa_baru
        print("  fakta: %d panggilan tersimpan (+%d fakta), %d lagi | %.0f token/dtk" % (
            sudah_ada(f_fakta), n_f, max(0, sisa), stat["token_keluar"] / max(1e-9, stat["detik"])), flush=True)

    stat["token_per_detik"] = stat["token_keluar"] / max(1e-9, stat["detik"])
    stat["fakta_panggilan_tersimpan"] = sudah_ada(f_fakta)
    stat["percakapan_tersimpan"] = sudah_ada(f_dialog)
    stat["sft_panggilan_tersimpan"] = sudah_ada(f_sft)
    f_stat = os.path.join(a.keluar, a.nama + "_stat.json")
    if os.path.exists(f_stat):                  # dilanjutkan: jumlahkan dengan sesi sebelumnya
        lama = json.load(open(f_stat))
        stat["token_keluar"] += lama.get("token_keluar", 0)
        stat["detik"] += lama.get("detik", 0.0)
        stat["token_per_detik"] = stat["token_keluar"] / max(1e-9, stat["detik"])
    json.dump(stat, open(f_stat, "w"), indent=1)
    print("SELESAI %s: %d token keluaran, %.0f dtk, %.0f token/dtk"
          % (a.nama, stat["token_keluar"], stat["detik"], stat["token_per_detik"]))


if __name__ == "__main__":
    main()
