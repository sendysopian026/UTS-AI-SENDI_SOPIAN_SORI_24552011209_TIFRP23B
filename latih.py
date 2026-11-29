"""latih.py - pelatihan, pemilihan model (CV), evaluasi test 1x, dan penyimpanan joblib.

Jalankan:  python latih.py
Hasil   :  models/wine_pipeline.joblib  dan  models/wine_metadata.joblib
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.neighbors import KNeighborsClassifier

import fitur as F

SEED = 42
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"


def bangun_pipeline(estimator, varian="ganti"):
    """Pipeline lengkap: rekayasa fitur -> imputasi median -> scaling -> model.

    Semua statistik (median, mean, std) dipelajari HANYA dari data yang dipakai fit()."""
    return Pipeline([
        ("fitur", FunctionTransformer(F.buat_fitur, kw_args={"varian": varian})),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ 1. Data & audit
    df = F.muat_data()
    audit = F.audit_data(df)
    print("== AUDIT DATA ==")
    for k in ("bentuk", "total_missing", "duplikat", "nilai_nol_atau_negatif", "distribusi_kelas"):
        print(f"{k}: {audit[k]}")

    X = df[F.FITUR_ASLI]
    y = df[F.TARGET]

    # ------------------------------------------------------------------ 2. SPLIT DULU
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    print("\nPasangan korelasi tinggi (|r| >= 0.7, dari data TRAIN):")
    print(F.pasangan_korelasi_tinggi(pd.concat([X_train, y_train], axis=1)).round(3).to_string())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    skor = ["accuracy", "f1_macro"]

    # ------------------------------------------------------------------ 3. Ablasi fitur (CV di train)
    print("\n== ABLASI FEATURE ENGINEERING (5-fold CV, data train, model: Logistic Regression) ==")
    abl = []
    for v in F.VARIAN:
        hasil = cross_validate(bangun_pipeline(LogisticRegression(max_iter=2000), v),
                               X_train, y_train, cv=cv, scoring=skor)
        abl.append({"varian": v,
                    "cv_accuracy": hasil["test_accuracy"].mean(),
                    "cv_f1_macro": hasil["test_f1_macro"].mean()})
    abl = pd.DataFrame(abl)
    print(abl.round(4).to_string(index=False))
    # Varian dipilih murni dari skor CV (data train), bukan dari data test
    varian_terpilih = abl.sort_values("cv_f1_macro", ascending=False).iloc[0]["varian"]
    print(f"Varian fitur terpilih: {varian_terpilih}")

    # ------------------------------------------------------------------ 4. Bandingkan algoritma (CV di train)
    kandidat = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }
    print(f"\n== PERBANDINGAN MODEL (5-fold CV, data train, varian fitur: {varian_terpilih}) ==")
    baris = []
    for nama, est in kandidat.items():
        h = cross_validate(bangun_pipeline(est, varian_terpilih), X_train, y_train,
                           cv=cv, scoring=skor)
        baris.append({"model": nama,
                      "cv_accuracy_mean": h["test_accuracy"].mean(),
                      "cv_accuracy_std": h["test_accuracy"].std(),
                      "cv_f1_macro_mean": h["test_f1_macro"].mean(),
                      "cv_f1_macro_std": h["test_f1_macro"].std()})
    tabel_cv = pd.DataFrame(baris).sort_values("cv_f1_macro_mean", ascending=False)
    print(tabel_cv.round(4).to_string(index=False))

    nama_terbaik = tabel_cv.iloc[0]["model"]
    print(f"\nModel terpilih (CV f1_macro tertinggi): {nama_terbaik}")

    # ------------------------------------------------------------------ 5. Fit final & evaluasi test SATU KALI
    pipeline = bangun_pipeline(kandidat[nama_terbaik], varian_terpilih)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    kelas = list(pipeline.classes_)

    metrik = {
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro"),
        "recall_macro": recall_score(y_test, pred, average="macro"),
        "f1_macro": f1_score(y_test, pred, average="macro"),
    }
    cm = confusion_matrix(y_test, pred, labels=kelas)
    laporan = classification_report(y_test, pred, output_dict=True)

    print("\n== EVALUASI DATA TEST (sekali) ==")
    for k, v in metrik.items():
        print(f"{k}: {v:.4f}")
    print("\nConfusion matrix (baris=aktual, kolom=prediksi):", kelas)
    print(cm)
    print("\n" + classification_report(y_test, pred))

    # ------------------------------------------------------------------ 6. Simpan (joblib)
    metadata = {
        "nama_model": nama_terbaik,
        "varian_fitur": varian_terpilih,
        "kelas": kelas,
        "fitur_input": F.FITUR_ASLI,
        # statistik dari DATA TRAIN, dipakai app.py untuk rentang & nilai awal slider
        "statistik_train": X_train.agg(["min", "max", "median"]).T.round(3).to_dict("index"),
        "metrik_test": metrik,
        "confusion_matrix": cm.tolist(),
        "laporan_klasifikasi": laporan,
        "tabel_cv": tabel_cv.to_dict("records"),
        "ablasi_fitur": abl.to_dict("records"),
        "ukuran": {"train": len(X_train), "test": len(X_test)},
        "seed": SEED,
    }
    joblib.dump(pipeline, MODEL_DIR / "wine_pipeline.joblib")
    joblib.dump(metadata, MODEL_DIR / "wine_metadata.joblib")
    print("\nTersimpan di folder models/:", [p.name for p in sorted(MODEL_DIR.glob('*.joblib'))])


if __name__ == "__main__":
    main()
