"""fitur.py - fungsi audit data dan feature engineering untuk Kasus 1 (Wine).

File ini DIIMPOR oleh latih.py dan app.py. Karena pipeline yang disimpan joblib
memanggil fungsi `buat_fitur` dari modul ini, fitur.py harus ada di folder yang
sama saat model dimuat.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "kultivar"

# 13 kolom mentah hasil analisis kimia (tidak ada kolom ID / kolom bocor target)
FITUR_ASLI = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
    "color_intensity", "hue", "od280_od315_of_diluted_wines", "proline",
]

# Fitur rasio dari pasangan fitur yang saling berkorelasi tinggi
FITUR_RASIO = [
    "rasio_flavanoid_fenol",       # flavanoids / total_phenols            (r = 0.86)
    "rasio_od280_flavanoid",       # od280_od315 / flavanoids              (r = 0.79)
    "rasio_proantosianin_fenol",   # proanthocyanins / total_phenols       (r = 0.61)
]

# Kolom asli yang dibuang pada varian "ganti" (redundan dengan flavanoids + rasio)
KOLOM_DIBUANG = ["total_phenols"]

VARIAN = ("asli", "tambah", "ganti")


def muat_data(path=None):
    """Baca CSV. Default: dataset/kasus01_wine.csv relatif terhadap file ini."""
    if path is None:
        path = Path(__file__).resolve().parent / "dataset" / "kasus01_wine.csv"
    return pd.read_csv(path)


def audit_data(df):
    """Audit: bentuk, tipe, missing, duplikat, nilai tidak wajar, distribusi kelas."""
    num = df[FITUR_ASLI]
    return {
        "bentuk": df.shape,
        "tipe_data": df.dtypes.astype(str).to_dict(),
        "total_missing": int(df.isna().sum().sum()),
        "duplikat": int(df.duplicated().sum()),
        "nilai_nol_atau_negatif": int((num <= 0).sum().sum()),
        "distribusi_kelas": df[TARGET].value_counts().to_dict(),
        "rentang": num.agg(["min", "max"]).T.to_dict("index"),
    }


def pasangan_korelasi_tinggi(df, ambang=0.7):
    """Daftar pasangan fitur dengan |korelasi| >= ambang (dihitung dari data yang diberikan)."""
    c = df[FITUR_ASLI].corr().abs()
    atas = c.where(np.triu(np.ones(c.shape), k=1).astype(bool)).stack()
    return atas[atas >= ambang].sort_values(ascending=False)


def _bagi(a, b):
    """Pembagian aman: pembagi 0 -> NaN (nanti diisi imputer median dari data train)."""
    b = b.replace(0, np.nan)
    return a / b


def buat_fitur(X, varian="ganti"):
    """Transformer tanpa 'belajar' dari data (stateless), sehingga aman dipakai sebelum split.

    varian:
      'asli'   -> 13 fitur mentah saja (baseline)
      'tambah' -> 13 fitur mentah + 3 rasio
      'ganti'  -> 13 fitur mentah + 3 rasio, lalu buang kolom redundan (total_phenols)
    """
    X = pd.DataFrame(X).copy()
    if varian == "asli":
        return X[FITUR_ASLI]
    X["rasio_flavanoid_fenol"] = _bagi(X["flavanoids"], X["total_phenols"])
    X["rasio_od280_flavanoid"] = _bagi(X["od280_od315_of_diluted_wines"], X["flavanoids"])
    X["rasio_proantosianin_fenol"] = _bagi(X["proanthocyanins"], X["total_phenols"])
    kolom = FITUR_ASLI + FITUR_RASIO
    if varian == "ganti":
        kolom = [k for k in kolom if k not in KOLOM_DIBUANG]
    return X[kolom]
