# Prediksi curah hujan per jam di Utara Karang Joang

Model regresi untuk memprediksi curah hujan per jam (mm/jam) di Utara Karang Joang, Balikpapan, dari data
reanalisis ERA5 dan observasi stasiun. Seluruh analisis ada di `Prediksi_Curah_Hujan.ipynb` dan mengikuti
tahapan CRISP-DM.

## Data

File `7. Dataset_Gabungan_Utama_New (4) - 7. Dataset_Gabungan_Utama_New (4).csv` berisi 56.088 baris data per
jam dari 7 Januari 2020 sampai 31 Mei 2026. Targetnya kolom `Hujan_Utara_KarangJoang`. Fiturnya suhu
permukaan, uap air, angin, dan tutupan awan dari ERA5, ditambah titik embun, kelembapan, dan arah angin dari
stasiun. Timestamp dalam UTC.

## Menjalankan notebook

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn xgboost matplotlib seaborn shap joblib jupyter
jupyter notebook Prediksi_Curah_Hujan.ipynb
```

Di VS Code, pilih interpreter `.venv` sebagai kernel. Satu kali jalan penuh butuh sekitar 12 menit, sebagian
besar untuk tuning. Ubah `RUN_TUNING = False` di bagian 4 untuk memakai hasil tuning yang tersimpan di
`models/tuning_results.joblib`.

Versi yang dipakai saat pengembangan: Python 3.13, pandas 3.1, scikit-learn 1.9, XGBoost 3.4, dan SHAP 0.54.

## Isi notebook

| Bagian | Isi |
|---|---|
| 1 | Business Understanding |
| 2 | Data Understanding: statistik, missing value, outlier, visualisasi |
| 3 | Data Preparation: imputasi, encoding, fitur lag, feature selection, transformasi, scaling, PCA |
| 4 | Modelling: Ridge, Random Forest, XGBoost, dan MLP, masing-masing dengan dan tanpa PCA |
| 5 | Evaluation dan interpretasi dengan SHAP |
| 6 | Perbandingan tiga cara menangani outlier dan missing value, lalu penyimpanan model final |

## Hasil

Model final adalah XGBoost tanpa PCA, dilatih pada data yang anomali fisiknya dijadikan NaN lalu diimputasi.
Hasil pada data test (Januari 2025 sampai Mei 2026):

| Model | MAE (mm/jam) | RMSE (mm/jam) | R² |
|---|---|---|---|
| XGBoost (final) | 0,271 | 0,822 | 0,464 |
| Persistence baseline | 0,288 | 0,932 | 0,311 |

F1 untuk mendeteksi ada atau tidaknya hujan sekitar 0,72. Model meremehkan hujan lebat dan sering terlambat
menangkap awal hujan. Fitur yang paling berpengaruh adalah curah hujan jam sebelumnya, disusul uap air
(`tcwv`), jam, dan kelembapan.

## Struktur folder

```
Prediksi_Curah_Hujan.ipynb          notebook utama
7. Dataset_Gabungan_...csv          data mentah
data/processed/                     hasil Data Preparation bagian 3 (fitur, target, komponen PCA)
models/best_model.joblib            model final (bagian 6.9)
models/best_model_bagian5.joblib    model terbaik bagian 5
models/preprocessing.joblib         transformer dari bagian 3
models/tuning_results.joblib        hasil tuning hyperparameter
models/hasil_evaluasi.csv           metrik semua model
models/prediksi_test.csv            prediksi tiap model di data test
```

## Memakai model final

```python
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("models/best_model.joblib")
X = pd.read_csv("data/processed/X_test.csv", index_col=0, parse_dates=True)
pred_mm = np.clip(np.expm1(bundle["model"].predict(X[bundle["features"]])), 0, None)
```

Model dilatih pada `log1p(hujan)`, jadi hasilnya dikembalikan ke mm/jam dengan `expm1`. Untuk data baru, 22
fitur di `bundle["features"]` (termasuk lag 1-3 jam) harus dibuat dulu dengan cara yang sama seperti fungsi
`make_features` di bagian 6.2.

## Keterbatasan

- Hanya ada 7 jam dengan hujan di atas 20 mm, sehingga prediksi untuk hujan lebat terlalu kecil.
- Model butuh data hujan jam sebelumnya, dan fitur ERA5 adalah data reanalisis. Untuk pemakaian real-time,
  keduanya perlu diganti dengan data yang sudah tersedia pada jam prediksi.
