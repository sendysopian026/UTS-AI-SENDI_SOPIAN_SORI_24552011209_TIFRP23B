# UTS Intelegensi Buatan – Kasus 1: Klasifikasi Kultivar Anggur

**Nama:** Sendi Sopian Sori
**NIM:** 24552011209
**Kelas:** TIF RP 23B

Klasifikasi kultivar anggur (A, B, C) dari 13 hasil analisis kimia.

## Isi repository
- `fitur.py` – audit data dan feature engineering (3 fitur rasio)
- `latih.py` – pelatihan, perbandingan model (CV), evaluasi, penyimpanan joblib
- `app.py` – aplikasi Streamlit
- `models/` – pipeline dan metadata (joblib)
- `dataset/` – kasus01_wine.csv
- `notebook/kasus01_colab.ipynb` – notebook Google Colab

## Cara menjalankan
```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn
python latih.py
streamlit run app.py
```

## Hasil (data uji, 36 sampel)
Model: Logistic Regression · Accuracy 0,944 · F1 (macro) 0,945
