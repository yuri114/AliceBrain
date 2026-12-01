"""Bangun notebook Colab VALIDASI JURI GENERATOR (22 Nov 2026). Butir ditanam (tanpa unggah berkas).

Butir = 472 calon Langkah 0 (kolam0) + 300 balasan klasifikasi v2 (gagal2), semua berlabel panel v2 yang divalidasi user.
Generator TIDAK melihat label apa pun.

Pakai: python colab/buat_notebook_juri.py      -> colab/alicebrain_juri.ipynb    (validasi C pertama, id seed 1400)
       python colab/buat_notebook_juri.py c2   -> colab/alicebrain_juri_c2.ipynb (C2: 3 varian + peluang L, set setel/uji)
"""
import io
import json
import os
import random
import sys

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
os.chdir(AKAR)
import klasifikasi_gagal as kg   # noqa: E402
import ukur_kolam_domain as kd   # noqa: E402

MODEL = "GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct"
OUT_DIR = os.path.join(AKAR, "data", "colab_juri")
KELUAR_DRIVE = "'/content/drive/MyDrive/alicebrain_colab/juri'"


def sel_kode(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def sel_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def sel_awal(judul):
    return [
        sel_md(judul),
        sel_kode("from google.colab import drive\ndrive.mount('/content/drive')\n"
                 "KELUAR = " + KELUAR_DRIVE + "\nimport os; os.makedirs(KELUAR, exist_ok=True); print(KELUAR)\n"),
        sel_md("## 1. Pasang vLLM (~3-5 menit)\nKalau diminta *restart runtime*, lakukan, lalu jalankan ulang sel Drive.\n"),
        sel_kode("!pip install -q vllm\n!pip uninstall -y -q torchaudio\n!nvidia-smi | head -4\n"),
        sel_md("## 2. Token Hugging Face (model berpagar)\n"),
        sel_kode("from huggingface_hub import login\nlogin()\n"),
        sel_md("## 3. Tulis butir & skrip\n"),
    ]


def simpan_nb(sel, nama):
    nb = {"cells": sel, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    keluar = os.path.join(AKAR, "colab", nama)
    json.dump(nb, io.open(keluar, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return keluar


def main():
    v, _, pesan, butir = kd.data()
    sumber = [("kolam0", u, v["pesan"][i], c) for (i, c), u in sorted(butir.items(), key=lambda x: x[1])]
    sumber += [("gagal2", i, p, b) for i, (p, b) in enumerate(kg.butir())]
    r = random.Random(1400)
    kode = r.sample(range(100000, 999999), len(sumber))
    urut = list(range(len(sumber)))
    r.shuffle(urut)
    items = [{"id": kode[k], "pesan": sumber[k][2], "balasan": sumber[k][3]} for k in urut]
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump({str(kode[k]): [sumber[k][0], sumber[k][1]] for k in range(len(sumber))},
              io.open(os.path.join(OUT_DIR, "kunci_juri.json"), "w"))
    kode_py = io.open(os.path.join(AKAR, "colab", "juri_colab_v1_SEBELUM_c2.py"), encoding="utf-8").read()
    sel = sel_awal("# AliceBrain -- VALIDASI JURI GENERATOR (Sahabat-AI 9B)\n\n"
                   "Generator melabeli %d balasan (L/P/K/G/R, rubrik klasifikasi v2) TANPA melihat label panel. Runtime: "
                   "**L4 GPU**. Perkiraan < 10 menit (~1 CU). Berkas ke `MyDrive/alicebrain_colab/juri/`.\n" % len(items))
    sel += [
        sel_kode("%%writefile /content/butir_juri.json\n" + json.dumps(items, ensure_ascii=False) + "\n"),
        sel_kode("%%writefile /content/juri_colab.py\n" + kode_py),
        sel_md("## 4. Jalankan\nKalau gagal memuat model dengan pesan soal `kv_cache_dtype`/fp8: ubah `--kv-fp8 1` jadi `--kv-fp8 0`.\n"),
        sel_kode("%%cd /content\n!python juri_colab.py --model " + MODEL + " --butir /content/butir_juri.json --keluar \"$KELUAR\" "
                 "--nama juri_val --kv-fp8 1\n!cat \"$KELUAR\"/juri_val_stat.json\n!wc -l \"$KELUAR\"/juri_val_label.tsv\n"),
        sel_md("## 5. Unduh\nUnduh `juri_val_label.tsv` dan `juri_val_stat.json` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_juri\\`.\n"),
    ]
    print("notebook: %s | butir %d" % (simpan_nb(sel, "alicebrain_juri.ipynb"), len(items)))


def main_c2():
    """C2: bagi PESAN v41 jadi set setel/uji (seed 1401); 10 contoh few-shot dari set setel (label panel bulat 3/3, seed 1402)
    dikeluarkan dari penilaian."""
    v, _, pesan, butir = kd.data()
    P0 = json.load(io.open(os.path.join(AKAR, "data", "uji_bicara", "kolam0_panel.json")))
    P2 = json.load(io.open(os.path.join(AKAR, "data", "uji_bicara", "gagal2_v41_panel.json")))
    setel = set(random.Random(1401).sample(range(len(v["pesan"])), len(v["pesan"]) // 2))
    sumber = [("kolam0", u, i, v["pesan"][i], c) for (i, c), u in sorted(butir.items(), key=lambda x: x[1])]
    sumber += [("gagal2", i, i, p, b) for i, (p, b) in enumerate(kg.butir())]
    pn = lambda s_: P0 if s_ == "kolam0" else P2
    r = random.Random(1402)
    contoh, dipakai = [], set()
    for want, n in (("L", 4), ("P", 3), ("K", 1), ("G", 1), ("R", 1)):
        cand = [k for k, x in enumerate(sumber) if x[2] in setel and pn(x[0])["panel"][str(x[1])] == want
                and len(set(pn(x[0])["juri"][str(x[1])].values())) == 1]
        for k in r.sample(cand, n):
            dipakai.add(k)
            contoh.append({"pesan": sumber[k][3], "balasan": sumber[k][4], "label": want})
    r.shuffle(contoh)
    kode = random.Random(1403).sample(range(100000, 999999), len(sumber))
    urut = list(range(len(sumber)))
    random.Random(1404).shuffle(urut)
    items = [{"id": kode[k], "pesan": sumber[k][3], "balasan": sumber[k][4]} for k in urut]
    os.makedirs(OUT_DIR, exist_ok=True)
    bagian = lambda k: "contoh" if k in dipakai else ("setel" if sumber[k][2] in setel else "uji")
    json.dump({str(kode[k]): [sumber[k][0], sumber[k][1], bagian(k)] for k in range(len(sumber))},
              io.open(os.path.join(OUT_DIR, "kunci_juri_c2.json"), "w"))
    kode_py = io.open(os.path.join(AKAR, "colab", "juri_colab.py"), encoding="utf-8").read()
    jalan = ""
    for n in ("v2", "inti", "inti_fs"):
        jalan += ("!python juri_colab.py --model " + MODEL + " --butir /content/butir_juri.json --keluar \"$KELUAR\" "
                  "--nama juri_c2_" + n + " --varian " + n + " --contoh /content/contoh_juri.json --kv-fp8 1\n"
                  "!cat \"$KELUAR\"/juri_c2_" + n + "_stat.json\n")
    sel = sel_awal("# AliceBrain -- VALIDASI JURI GENERATOR C2 (3 varian prompt + peluang L)\n\n"
                   "Lanjutan validasi C (gagal tipis: sepakat 77%%, terlalu longgar). %d butir, 3 varian: v2 (rubrik sama, "
                   "kini dgn peluang L), inti (tulis inti pesan dulu), inti_fs (inti + 10 contoh berlabel). Runtime: **L4 GPU**, "
                   "~5-10 menit (~1 CU). Berkas ke `MyDrive/alicebrain_colab/juri/`.\n" % len(items))
    sel += [
        sel_kode("%%writefile /content/butir_juri.json\n" + json.dumps(items, ensure_ascii=False) + "\n"),
        sel_kode("%%writefile /content/contoh_juri.json\n" + json.dumps(contoh, ensure_ascii=False) + "\n"),
        sel_kode("%%writefile /content/juri_colab.py\n" + kode_py),
        sel_md("## 4. Jalankan 3 varian (satu sel, berurutan)\nKalau gagal memuat model soal `kv_cache_dtype`/fp8: ganti "
               "`--kv-fp8 1` jadi `--kv-fp8 0` di ketiga baris.\n"),
        sel_kode("%cd /content\n" + jalan + "!wc -l \"$KELUAR\"/juri_c2_*_label.tsv\n"),
        sel_md("## 5. Unduh\nUnduh `juri_c2_*_label.tsv` dan `juri_c2_*_stat.json` dari `MyDrive/alicebrain_colab/juri/` ke "
               "`D:\\Project Pribadi\\AliceBrain\\data\\colab_juri\\`.\n"),
    ]
    n_set = sum(1 for k in range(len(sumber)) if bagian(k) == "setel")
    print("notebook C2: %s | butir %d (setel %d, contoh 10, uji %d)" % (
        simpan_nb(sel, "alicebrain_juri_c2.ipynb"), len(items), n_set, len(items) - n_set - 10))


def main_dpo(nama="dpo"):
    """DPO langkah 2 (23 Nov): label C untuk kolam calon DPO (data/<nama>/butir_juri_dpo.json, dari
    data_prep/siapkan_dpo_calon.py). Skrip & rubrik = konfigurasi C yang DIVALIDASI (juri_colab_v1_SEBELUM_c2.py).
    Nama keluaran juri_<nama>_label.tsv -- berbeda per putaran supaya lanjut-bila-terputus tak melewati id putaran lain."""
    items = json.load(io.open(os.path.join(AKAR, "data", nama, "butir_juri_dpo.json"), encoding="utf-8"))
    kode_py = io.open(os.path.join(AKAR, "colab", "juri_colab_v1_SEBELUM_c2.py"), encoding="utf-8").read()
    sel = sel_awal("# AliceBrain -- LABEL DPO OLEH JURI GENERATOR (Sahabat-AI 9B)\n\n"
                   "Generator melabeli %d calon balasan (L/P/K/G/R, rubrik klasifikasi v2 yang sudah divalidasi). Runtime: "
                   "**L4 GPU**. Aman bila terputus: jalankan ulang sel 4, id yang sudah ada dilewati. Berkas ke "
                   "`MyDrive/alicebrain_colab/juri/`.\n" % len(items))
    sel += [
        sel_kode("%%writefile /content/butir_juri_dpo.json\n" + json.dumps(items, ensure_ascii=False) + "\n"),
        sel_kode("%%writefile /content/juri_colab.py\n" + kode_py),
        sel_md("## 4. Jalankan\nKalau gagal memuat model dengan pesan soal `kv_cache_dtype`/fp8: ubah `--kv-fp8 1` jadi `--kv-fp8 0`.\n"),
        sel_kode("%cd /content\n!python juri_colab.py --model " + MODEL + " --butir /content/butir_juri_dpo.json --keluar \"$KELUAR\" "
                 "--nama juri_" + nama + " --kv-fp8 1\n!cat \"$KELUAR\"/juri_" + nama + "_stat.json\n!wc -l \"$KELUAR\"/juri_" + nama
                 + "_label.tsv\n"),
        sel_md("## 5. Unduh\nUnduh `juri_" + nama + "_label.tsv` dan `juri_" + nama + "_stat.json` ke "
               "`D:\\Project Pribadi\\AliceBrain\\data\\" + nama + "\\`.\n"),
    ]
    print("notebook DPO: %s | butir %d" % (simpan_nb(sel, "alicebrain_juri_%s.ipynb" % nama), len(items)))


def main_besar():
    """VALIDASI JURI MODEL TERBUKA BESAR (23 Nov): 364 butir C-L validasi_juri_murah.py (murah.tsv, id = kunci_juri_murah.json).
    Tiga calon, satu sel per runtime. Rubrik & urai identik konfigurasi C tervalidasi (colab/juri_colab_besar.py)."""
    src = os.path.join(AKAR, "data", "colab_juri", "murah.tsv")
    items = []
    for l in io.open(src, encoding="utf-8").read().split("\n")[1:]:
        x = l.split("\t")
        if len(x) >= 3:
            items.append({"id": int(x[0]), "pesan": x[1], "balasan": x[2]})
    kode_py = io.open(os.path.join(AKAR, "colab", "juri_colab_besar.py"), encoding="utf-8").read()
    jalan = lambda model, nama, extra: sel_kode(
        "%cd /content\n!python juri_colab_besar.py --model " + model + " --butir /content/butir_besar.json --keluar \"$KELUAR\" "
        "--nama " + nama + " " + extra + "\n!cat \"$KELUAR\"/" + nama + "_stat.json\n")
    sel = sel_awal("# AliceBrain -- VALIDASI JURI MODEL TERBUKA BESAR (pengganti juri A)\n\n"
                   "%d butir (yang disebut L oleh generator) dilabeli L/P/K/G/R. Label dibandingkan dgn panel Opus di laptop "
                   "(validasi_juri_murah.py). Jalankan **sel 4a di runtime L4**, lalu **ganti runtime ke A100** (atau H100) dan "
                   "jalankan ulang sel 1-3, lalu 4b dan 4c. Boleh hanya sebagian. Gemma 3 berpagar: setujui lisensinya di halaman "
                   "Hugging Face model itu dulu. Berkas ke `MyDrive/alicebrain_colab/juri/`.\n" % len(items))
    sel += [
        sel_kode("%%writefile /content/butir_besar.json\n" + json.dumps(items, ensure_ascii=False) + "\n"),
        sel_kode("%%writefile /content/juri_colab_besar.py\n" + kode_py),
        sel_md("## 4a. Runtime L4 -- Qwen3 14B (fp8 otomatis)\n"),
        jalan("Qwen/Qwen3-14B", "besar_qwen3_14b", "--no-think 1 --kuant auto"),
        sel_md("## 4b. Runtime A100/H100 -- Gemma 3 27B (bobot fp8; muat di A100 40 GB)\n"),
        jalan("google/gemma-3-27b-it", "besar_gemma3_27b", "--kuant fp8"),
        sel_md("## 4c. Runtime A100/H100 -- Qwen3 32B (bobot fp8)\nKalau kehabisan memori di A100 40 GB: tambah `--len 1024`.\n"),
        jalan("Qwen/Qwen3-32B", "besar_qwen3_32b", "--no-think 1 --kuant fp8 --mem 0.95"),
        sel_md("## 5. Unduh\nUnduh `besar_*_label.tsv` dan `besar_*_stat.json` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_juri\\`.\n"),
    ]
    print("notebook besar: %s | butir %d" % (simpan_nb(sel, "alicebrain_juri_besar.ipynb"), len(items)))


if __name__ == "__main__":
    {"c2": main_c2, "dpo": main_dpo, "dpo2": lambda: main_dpo("dpo2"), "dpo3": lambda: main_dpo("dpo3"), "dpo4": lambda: main_dpo("dpo4"), "besar": main_besar}.get(
        sys.argv[1] if sys.argv[1:] else "", main)()
