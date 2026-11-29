"""app.py - Aplikasi Streamlit: prediksi kultivar anggur dari analisis kimia.

Jalankan:  streamlit run app.py
Syarat  :  python latih.py sudah dijalankan (folder models/ terisi) dan fitur.py ada di folder yang sama.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import fitur as F  # dibutuhkan agar pipeline joblib bisa di-load (fungsi buat_fitur)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

st.set_page_config(page_title="Klasifikasi Kultivar Anggur", page_icon="🍷", layout="wide")


@st.cache_resource
def muat_model():
    pipeline = joblib.load(MODEL_DIR / "wine_pipeline.joblib")
    meta = joblib.load(MODEL_DIR / "wine_metadata.joblib")
    return pipeline, meta


try:
    pipeline, meta = muat_model()
except FileNotFoundError:
    st.error("File model belum ada di folder `models/`. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

kelas = meta["kelas"]
stat = meta["statistik_train"]

st.title("🍷 Klasifikasi Kultivar Anggur")
st.caption(f"Model: **{meta['nama_model']}** · Fitur: varian *{meta['varian_fitur']}* · "
           f"Data latih {meta['ukuran']['train']} · Data uji {meta['ukuran']['test']}")

tab_prediksi, tab_evaluasi, tab_info = st.tabs(["🔮 Prediksi", "📊 Evaluasi model", "ℹ️ Info"])

# ---------------------------------------------------------------- Tab Prediksi
with tab_prediksi:
    st.subheader("Masukkan hasil analisis kimia (nilai mentah)")
    st.write("Rentang input diambil dari data latih; nilai awal = median data latih.")

    nilai = {}
    kolom_ui = st.columns(3)
    for i, nama in enumerate(meta["fitur_input"]):
        s = stat[nama]
        lo, hi, med = float(s["min"]), float(s["max"]), float(s["median"])
        span = hi - lo
        with kolom_ui[i % 3]:
            nilai[nama] = st.number_input(
                nama, min_value=round(max(lo - 0.25 * span, 0.01), 3),
                max_value=round(hi + 0.25 * span, 3), value=med,
                step=round(span / 100, 3), format="%.3f", key=f"in_{nama}")

    if st.button("Prediksi kultivar", type="primary"):
        X_baru = pd.DataFrame([nilai])[meta["fitur_input"]]
        hasil = pipeline.predict(X_baru)[0]
        proba = pipeline.predict_proba(X_baru)[0]

        st.success(f"Prediksi: **{hasil}** (probabilitas {proba.max():.1%})")
        df_p = pd.DataFrame({"Kultivar": kelas, "Probabilitas": proba}).set_index("Kultivar")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.bar_chart(df_p)
        with c2:
            st.dataframe(df_p.style.format("{:.2%}"), width="stretch")
        if proba.max() < 0.7:
            st.warning("Keyakinan model relatif rendah; hasil perlu dikonfirmasi.")

# ---------------------------------------------------------------- Tab Evaluasi
with tab_evaluasi:
    st.subheader("Metrik pada data uji (dievaluasi satu kali)")
    m = meta["metrik_test"]
    cols = st.columns(4)
    for col, (k, label) in zip(cols, [("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"),
                                      ("recall_macro", "Recall (macro)"), ("f1_macro", "F1 (macro)")]):
        col.metric(label, f"{m[k]:.3f}")

    st.markdown("**Confusion matrix** (baris = aktual, kolom = prediksi)")
    cm = pd.DataFrame(meta["confusion_matrix"], index=[f"Aktual {k}" for k in kelas],
                      columns=[f"Prediksi {k}" for k in kelas])
    st.dataframe(cm, width="stretch")

    st.markdown("**Laporan per kelas**")
    lap = pd.DataFrame(meta["laporan_klasifikasi"]).T.loc[kelas + ["macro avg", "weighted avg"]]
    st.dataframe(lap.round(3), width="stretch")

    st.markdown("**Perbandingan algoritma (5-fold cross-validation pada data latih)**")
    st.dataframe(pd.DataFrame(meta["tabel_cv"]).round(4), width="stretch", hide_index=True)

    st.markdown("**Ablasi feature engineering (CV, Logistic Regression)**")
    st.dataframe(pd.DataFrame(meta["ablasi_fitur"]).round(4), width="stretch", hide_index=True)

    st.info("Data uji hanya 36 sampel, sehingga satu kesalahan prediksi mengubah accuracy ±2,8 poin. "
            "Skor CV pada data latih memberi gambaran yang lebih stabil.")

# ---------------------------------------------------------------- Tab Info
with tab_info:
    st.markdown("""
**Alur pipeline:** input mentah → fitur rasio → imputasi median → standardisasi → model.
Semua statistik preprocessing hanya dipelajari dari data latih.

**Fitur rasio yang ditambahkan**
- `rasio_flavanoid_fenol` = flavanoids / total_phenols
- `rasio_od280_flavanoid` = od280_od315_of_diluted_wines / flavanoids
- `rasio_proantosianin_fenol` = proanthocyanins / total_phenols

Aplikasi ini untuk keperluan pembelajaran, bukan alat penentu kualitas anggur yang sebenarnya.
""")
