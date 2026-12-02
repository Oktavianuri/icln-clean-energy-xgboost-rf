# Komparasi Algoritma XGBoost dan Random Forest untuk Prediksi Harga Indeks Energi Bersih Global Berdasarkan Indikator Makroekonomi

Repositori resmi untuk replikasi kode, dataset, dan hasil eksperimen artikel penelitian pada **Switch: Jurnal Sains dan Teknologi Informasi**.

**Penulis:**
- **Daffa Oktavianuri Ramadhan** — Program Studi Sains Data, Universitas Islam Negeri K.H. Abdurrahman Wahid Pekalongan (`daffaoktavian5@gmail.com`)
- **Umi Mahmudah** — Program Studi Sains Data, Universitas Islam Negeri K.H. Abdurrahman Wahid Pekalongan

---

## 1. Deskripsi Dataset

Dataset `Dataset_Clean_Energy_ICLN_2021_2025.csv` berisi **1.253 observasi perdagangan harian** (5 Januari 2021 – 30 Desember 2025) yang diekstraksi dari Yahoo Finance tanpa *missing values*:

| Variabel | Ticker | Peran | Satuan |
| :--- | :--- | :--- | :--- |
| `ICLN_Close` | `ICLN` | Target ($Y$) | USD |
| `VIX_Index` | `^VIX` | Prediktor Makro ($X_1$) | Poin Indeks |
| `US10Y_Yield` | `^TNX` | Prediktor Makro ($X_2$) | Persen (%) |
| `DXY_Dollar` | `DX-Y.NYB` | Prediktor Makro ($X_3$) | Poin Indeks |
| `NatGas_Price` | `NG=F` | Prediktor Makro ($X_4$) | USD/MMBtu |
| `ICLN_Lag1` | $Y_{t-1}$ | Memori Autoregresif ($X_5$) | USD |

---

## 2. Protokol Metodologi & Anti-Leakage

- **Partisi Kronologis 80:20 (`shuffle=False`):**
  - *Training Set*: 1.002 baris awal (5 Januari 2021 – 27 Desember 2024).
  - *Testing Set*: 251 baris terakhir (30 Desember 2024 – 30 Desember 2025).
- **Pipeline StandardScaler per Fold:** `StandardScaler` dibungkus di dalam `sklearn.pipeline.Pipeline` sebelum `GridSearchCV` (`TimeSeriesSplit` 5-*fold*) sehingga parameter normalisasi dihitung ulang secara terpisah pada setiap lipatan validasi.
- **Reproduksibilitas:** Seluruh proses acak dikunci dengan `random_state = 42`.
- **Skenario Pengujian & Ablasi (pada *Testing Set* yang sama, $n = 251$):**
  1. **Baseline Naif (*Persistence* / *Random Walk*):** $\hat{y}_t = y_{t-1}$.
  2. **Lag-Only:** Hanya menggunakan `ICLN_Lag1`.
  3. **Utama (Kontemporer / *Nowcasting*):** `ICLN_Lag1` + 4 indikator makro hari $t$.
  4. **Strict Forecasting (*One-Step-Ahead*):** `ICLN_Lag1` + 4 indikator makro tergeser 1 hari bursa ($t-1$).

---

## 3. Ringkasan Hasil Evaluasi (*Testing Set*, $n = 251$)

| Skenario | Model | RMSE Test (USD) | MAE Test (USD) | MAPE Test (%) | $R^2$ Test |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline Naif | Persistence ($Y_{t-1}$) | **0.2047** | **0.1529** | **1.1222%** | **0.9908** |
| Lag-Only | Random Forest | 0.2661 | 0.2027 | 1.5066% | 0.9844 |
| Lag-Only | XGBoost | 0.2749 | 0.2103 | 1.5858% | 0.9834 |
| Utama (Lag1 + Makro $t$) | Random Forest | 0.3063 | 0.2390 | 1.8298% | 0.9794 |
| Utama (Lag1 + Makro $t$) | XGBoost | 0.4144 | 0.3387 | 2.7182% | 0.9622 |
| Strict (Lag1 + Makro $t-1$) | Random Forest | 0.2830 | 0.2188 | 1.6585% | 0.9824 |
| Strict (Lag1 + Makro $t-1$) | XGBoost | 0.3151 | 0.2576 | 1.9894% | 0.9782 |

Seluruh tabel evaluasi per *fold*, *feature importance* (MDI/Gain), *permutation importance*, dan 4 grafik resolusi 300 DPI tersedia di folder `results/`.

---

## 4. Cara Replikasi

### Opsi A: Google Colab (Direkomendasikan)
1. Unduh `icln_xgboost_rf_experiment.ipynb` dan `Dataset_Clean_Energy_ICLN_2021_2025.csv`.
2. Buka notebook di Google Colab, unggah file CSV ke direktori kerja Colab (`/content/`), lalu jalankan seluruh sel (*Runtime -> Run all*).

### Opsi B: Lingkungan Python Lokal
```bash
git clone [https://github.com/](https://github.com/)<USERNAME-KAMU>/icln-clean-energy-xgboost-rf.git
cd icln-clean-energy-xgboost-rf
pip install -r requirements.txt
jupyter notebook icln_xgboost_rf_experiment.ipynb
