"""Bangun notebook Colab VALIDASI JURI INDOBERT (26 Nov 2026). Data ditanam (tanpa unggah).
Pakai: python colab/buat_notebook_indobert.py  -> colab/alicebrain_indobert.ipynb
"""
import io
import json
import os

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(AKAR, "data", "colab_indobert")


def sel_kode(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def sel_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main():
    baca = lambda f: io.open(os.path.join(D, f), encoding="utf-8").read()
    kode = io.open(os.path.join(AKAR, "colab", "indobert_juri.py"), encoding="utf-8").read()
    jalan = lambda model, nama: sel_kode(
        "%cd /content\n!python indobert_juri.py --model " + model + " --data /content/ib --keluar \"$KELUAR\" --nama " + nama +
        "\n!cat \"$KELUAR\"/" + nama + "_stat.json\n")
    sel = [
        sel_md("# AliceBrain -- VALIDASI JURI INDOBERT\n\nClassifier L / bukan-L dilatih dari ~15.900 label juri A (Opus). "
               "Runtime: **L4 GPU**. Jalankan sel berurutan. Sel 4b (versi large) opsional. Berkas ke "
               "`MyDrive/alicebrain_colab/indobert/`.\n"),
        sel_kode("from google.colab import drive\ndrive.mount('/content/drive')\n"
                 "KELUAR = '/content/drive/MyDrive/alicebrain_colab/indobert'\nimport os; os.makedirs(KELUAR, exist_ok=True); "
                 "os.makedirs('/content/ib', exist_ok=True); print(KELUAR)\n"),
        sel_md("## 1. Pustaka\n"),
        sel_kode("!pip install -q -U transformers\n!nvidia-smi | head -4\n"),
        sel_md("## 2. Data & skrip\n"),
        sel_kode("%%writefile /content/ib/latih.jsonl\n" + baca("latih.jsonl")),
        sel_kode("%%writefile /content/ib/dev.jsonl\n" + baca("dev.jsonl")),
        sel_kode("%%writefile /content/ib/uji.json\n" + baca("uji.json") + "\n"),
        sel_kode("%%writefile /content/indobert_juri.py\n" + kode),
        sel_md("## 4a. IndoBERT base (~5-10 menit)\n"),
        jalan("indobenchmark/indobert-base-p1", "ib_base"),
        sel_md("## 4b. (opsional) IndoBERT large (~15-25 menit)\nKalau kehabisan memori, tambah `--bs 16`.\n"),
        jalan("indobenchmark/indobert-large-p2", "ib_large"),
        sel_md("## 5. Unduh\nUnduh `ib_*_label.tsv` dan `ib_*_stat.json` ke `D:\\Project Pribadi\\AliceBrain\\data\\colab_juri\\`.\n"),
    ]
    nb = {"cells": sel, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    keluar = os.path.join(AKAR, "colab", "alicebrain_indobert.ipynb")
    json.dump(nb, io.open(keluar, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("notebook:", keluar)


if __name__ == "__main__":
    main()
