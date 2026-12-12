Bahasa: Indonesia | [English](README.en.md)

# Analisis Sentimen Multimodal Ulasan E-Commerce Berbahasa Indonesia (3 Kelas)

Repositori ini memuat kode eksperimen, dataset, dokumen progres, serta hasil evaluasi proyek akhir mata kuliah Penambangan Data dari Kelompok 3. Proyek tersebut mengembangkan klasifikasi sentimen 3 kelas (negatif, netral, positif) pada ulasan produk elektronik e-commerce berbahasa Indonesia dengan memadukan representasi teks IndoBERT, arsitektur hibrida CNN-RNN yang mengacu pada Murfi et al. (2024), fitur tabular metadata transaksi, pelatihan full-train anti-imbalance, serta ensemble dengan kalibrasi prior-shift.

Ulasan e-commerce Indonesia sering dipenuhi singkatan tidak baku, pengulangan huruf, spam promosi, hingga ketidaksesuaian antara rating bintang dan isi komentar. Di sisi ketimpangan data, kelas positif mendominasi hingga 90,09% dari seluruh ulasan, sehingga akurasi semata tidak akan cukup menggambarkan kinerja model pada kelas minoritas. Karena itu, evaluasi di proyek ini memprioritaskan Macro-F1, Weighted-F1, Balanced Accuracy, dan Macro PR-AUC agar performa di tiap kelas dapat terlihat secara adil.

## Anggota Kelompok 3

| No | Nama Lengkap | NRP |
| :---: | :--- | :---: |
| 1 | Malfino Muhammad Willianz | `5054251028` |
| 2 | Intifada Afkar Lazain Muhammad | `5054251029` |
| 3 | Prima Surya Nusantara | `5054251036` |
| 4 | Lioneil Diyoel Trystan Tikupadang | `5054251037` |
| 5 | Jordan Sebastian Simatupang | `5054251038` |

## Ringkasan Dataset dan Praproses

Dataset yang dipakai berasal dari Mendeley Data (Sari, 2026) berlisensi CC BY 4.0 dengan total 203.787 ulasan dan 15 kolom pada kategori produk elektronik. Pada kondisi mentah, rasio kelas positif, negatif, dan netral mencapai 26,0 : 1,9 : 1,0. Dari total tersebut, 94.432 baris tidak memiliki teks ulasan, sementara sebagian besar teks berulang akibat spam atau duplikasi lintas kategori.

Tahap praproses disusun untuk mencegah data leakage sekaligus menjaga evaluasi tetap realistis. Pertama, baris tanpa teks disaring dan kategori produk asli (`true_category`) dipulihkan sebelum deduplikasi, menyisakan 36.813 ulasan unik. Teks `reviewTitle` dan `reviewContent` digabung lalu dibersihkan melalui tujuh tahap normalisasi yang dilengkapi kamus Colloquial Indonesian Lexicon (Salsabila et al., 2018), serta penandaan konflik rating dan teks sebagai indikasi label noise.

Pembagian data memakai Group Split 80/10/10 berbasis `itemId` agar tidak ada produk yang muncul bersamaan di himpunan latih, validasi, dan uji (0 overlap `itemId`). Seluruh 36.813 baris unik tetap dipertahankan supaya notebook dapat membandingkan dua skema latih pada data uji yang persis sama: skema undersampling 1:1:1 pada data latih (3.960 sampel, 1.320 per kelas) dan skema Full-Train pada seluruh data latih (30.534 sampel). Data validasi (4.061 sampel) dan data uji (2.218 sampel) dipertahankan pada distribusi aslinya supaya angka pengujian mencerminkan kondisi nyata.

| Split | Total | Negatif (0) | Netral (1) | Positif (2) | Noise Flag | `itemId` Unik |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Full (80% Asli) | 30.534 | 2.891 | 1.320 | 26.323 | - | 1.088 |
| Train (1:1:1 Undersampled) | 3.960 | 1.320 | 1.320 | 1.320 | 59 | 1.088 |
| Validation (10% Asli) | 4.061 | 340 | 203 | 3.518 | 87 | 315 |
| Test (10% Asli) | 2.218 | 289 | 110 | 1.819 | 62 | 318 |
| **Total Unik (`df_model`)** | **36.813** | **3.520** | **1.633** | **31.660** | **-** | **1.721** |

## Alur Pipeline dan Arsitektur Multimodal

Diagram alir berikut merangkum tahapan eksperimen dari data mentah hingga evaluasi akhir, termasuk dua cabang pemrosesan, pelatihan Full-Train, jalur integrasi model, serta slot plug-and-play untuk prediksi eksternal Qwen.

```mermaid
flowchart TD
    A["Raw Dataset (203.787 ulasan, 15 kolom)"] --> B["Filter 94.432 baris tanpa teks & pulihkan true_category"]
    B --> C["Deduplikasi, normalisasi teks 7 tahap + Colloquial Lexicon, & flag label noise"]
    C --> D["Group Split 80/10/10 berbasis itemId (0 product overlap)"]
    D --> E["Train US 1:1:1 (3.960) & Train Full (30.534)"]
    D --> F["Val (4.061) & Test (2.218) distribusi asli + split_contract.npz"]

    E --> G["Cabang Teks (MAX_LEN = 64)"]
    F --> G
    G --> G1["IndoBERT_BASE frozen (64 x 768)"]
    G --> G2["Standard Embedding (dim 64 / 100 / 128)"]
    G1 --> H["7 Arsitektur US (BO 10 trials + 5 runs) & Full-Train (Weighted CE / Focal Loss)"]
    G2 --> H

    E --> J["Cabang Tabular (20 fitur, fit ketat di Train)"]
    F --> J
    J --> J1["LightGBM (US & Full) + Tabular MLP"]
    J --> J2["Tabular MLP Encoder"]

    H --> K1["Intermediate Fusion: Concatenate & Gated Multimodal Unit (GMU)"]
    J2 --> K1

    H --> K2["Late Fusion & Ensemble (OOF 5-fold GroupKFold di Val)"]
    J1 --> K2
    Q["Slot Plug-in Eksternal: Prediksi Qwen (val_probs_qwen_*.npy & test_probs_qwen_*.npy)"] -.-> K2

    K1 --> L["OOF Prior-Shift / Threshold Calibration"]
    K2 --> L
    L --> M["Evaluasi Macro-F1, Uji Bootstrap & McNemar, t-SNE, & Audit Label Noise"]
```

## Struktur Repositori

```text
FP_DM_3/
├── README.md
├── README.en.md
├── LICENSE
├── .gitignore
├── .gitattributes
├── requirements.txt
├── notebooks/
│   └── FP_Sentimen_Review.ipynb
├── data/
│   └── raw/
│       └── raw_dataset.csv
├── docs/
│   ├── laporan_progres_kelompok3.pdf
│   └── references/
│       └── murfi_2024_2211.05273v1.pdf
└── results/
    ├── figures/
    │   ├── eda_*.png
    │   ├── preprocess_split_dist_3class_undersamp.png
    │   ├── model_comparison_3class_bert_vs_embedding.png
    │   ├── tsne_3class_bert_vs_embedding.png
    │   ├── tsne_3class_penultimate_test.png
    │   ├── ensemble_vs_fusion_calibration.png
    │   ├── ablation_3class_multimodal.png
    │   └── multimodal_3class_cm_prcurve.png
    ├── preds/
    │   ├── split_contract.npz
    │   ├── split_manifest.csv
    │   ├── calibration_config.json
    │   ├── val_probs_*.npy
    │   └── test_probs_*.npy
    └── tables/
        ├── paper_evaluation_3class_report.csv
        ├── best_hyperparameters_3class.csv
        ├── fulltrain_imbalance_comparison.csv
        ├── ensemble_calibration_comparison.csv
        ├── statistical_significance_tests.csv
        ├── ablation_3class_summary.csv
        └── audit_label_noise_comparison.csv
```

## Ringkasan Hasil Eksperimen

Seluruh skenario dilatih di Kaggle GPU dengan Adam (`lr = 1e-3`, maksimum 50 epoch), Early Stopping (`patience = 5`), regularisasi L2 per lapisan sesuai Tabel 2 Murfi et al. (2024), serta Bayesian Optimization sebanyak 10 trial. Seleksi model terbaik dari 5 pengulangan dikunci ketat pada `val_macro_f1` agar evaluasi uji sepenuhnya bebas dari kebocoran data.

### 1. Blok 1: Perbandingan 14 Model Teks (IndoBERT vs Standard Embedding)

IndoBERT unggul atas Standard Embedding pada Macro-F1 di seluruh 7 arsitektur dengan selisih rata-rata +4,63 poin persen. Pada kelompok model berbasis IndoBERT, `BERT-CNN-LSTM` mencatat Macro-F1 dan Balanced Accuracy tertinggi, `BERT-GRU-CNN` unggul pada Macro PR-AUC, sedangkan `BERT-CNN-GRU` unggul pada Weighted-F1 dan Accuracy.

| Representasi | Model | Kelompok | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BERT | **CNN-LSTM** | Hybrid | **0.6161 ± 0.0056** | 0.8407 ± 0.0067 | **0.6864 ± 0.0104** | 0.6106 ± 0.0069 | 0.8078 ± 0.0101 |
| BERT | GRU-CNN | Hybrid | 0.6122 ± 0.0124 | 0.8394 ± 0.0106 | 0.6785 ± 0.0059 | **0.6211 ± 0.0059** | 0.8062 ± 0.0198 |
| BERT | GRU | Single | 0.6116 ± 0.0093 | 0.8406 ± 0.0064 | 0.6783 ± 0.0140 | 0.6080 ± 0.0090 | 0.8088 ± 0.0107 |
| BERT | CNN-GRU | Hybrid | 0.6111 ± 0.0088 | **0.8415 ± 0.0097** | 0.6778 ± 0.0216 | 0.6158 ± 0.0110 | **0.8148 ± 0.0167** |
| BERT | LSTM-CNN | Hybrid | 0.6077 ± 0.0120 | 0.8324 ± 0.0137 | 0.6831 ± 0.0057 | 0.6110 ± 0.0047 | 0.7966 ± 0.0213 |
| BERT | CNN | Single | 0.6062 ± 0.0198 | 0.8301 ± 0.0247 | 0.6812 ± 0.0258 | 0.6158 ± 0.0093 | 0.7944 ± 0.0403 |
| BERT | LSTM | Single | 0.6005 ± 0.0110 | 0.8268 ± 0.0122 | 0.6801 ± 0.0111 | 0.6028 ± 0.0080 | 0.7884 ± 0.0173 |
| Embedding | LSTM-CNN | Hybrid | 0.5735 ± 0.0154 | 0.8020 ± 0.0193 | 0.6526 ± 0.0080 | 0.5815 ± 0.0073 | 0.7549 ± 0.0305 |
| Embedding | GRU-CNN | Hybrid | 0.5707 ± 0.0069 | 0.8044 ± 0.0076 | 0.6441 ± 0.0150 | 0.5713 ± 0.0021 | 0.7607 ± 0.0133 |
| Embedding | LSTM | Single | 0.5655 ± 0.0107 | 0.7979 ± 0.0099 | 0.6485 ± 0.0119 | 0.5781 ± 0.0065 | 0.7522 ± 0.0152 |
| Embedding | CNN-LSTM | Hybrid | 0.5632 ± 0.0187 | 0.7940 ± 0.0220 | 0.6442 ± 0.0161 | 0.5784 ± 0.0107 | 0.7403 ± 0.0333 |
| Embedding | CNN | Single | 0.5619 ± 0.0027 | 0.7840 ± 0.0120 | 0.6557 ± 0.0125 | 0.5748 ± 0.0070 | 0.7308 ± 0.0191 |
| Embedding | CNN-GRU | Hybrid | 0.5557 ± 0.0230 | 0.7903 ± 0.0305 | 0.6317 ± 0.0136 | 0.5775 ± 0.0118 | 0.7419 ± 0.0446 |
| Embedding | GRU | Single | 0.5507 ± 0.0140 | 0.7947 ± 0.0312 | 0.6126 ± 0.0292 | 0.5665 ± 0.0094 | 0.7509 ± 0.0548 |

Tabel lengkap beserta hyperparameter optimal per model tersimpan di [`results/tables/paper_evaluation_3class_report.csv`](results/tables/paper_evaluation_3class_report.csv) dan [`results/tables/best_hyperparameters_3class.csv`](results/tables/best_hyperparameters_3class.csv).

![Perbandingan 4 Metrik Prioritas IndoBERT vs Standard Embedding](results/figures/model_comparison_3class_bert_vs_embedding.png)

![Visualisasi t-SNE 3 Kelas Standard Embedding vs IndoBERT](results/figures/tsne_3class_bert_vs_embedding.png)

### 2. Blok 2: Pelatihan Full-Train (30.534 Baris) dan Intermediate Fusion

Mempertahankan seluruh 30.534 baris latih meningkatkan kinerja tabular LightGBM dari `Macro-F1 = 0,3727` (US) menjadi `0,4014` (Full-Train dengan `class_weight="balanced"`). Pada cabang teks, `Full-Train BERT-GRU-CNN` dengan Focal Loss mencapai `Macro-F1 = 0,6163`, `Weighted-F1 = 0,8526`, dan `PR-AUC = 0,6206`. Untuk fusi fitur menengah pada data US, **Gated Multimodal Unit (GMU)** (`Macro-F1 = 0,6159`, `Balanced Acc = 0,6991`) bekerja lebih stabil daripada Concatenate Fusion (`Macro-F1 = 0,6091`, `Balanced Acc = 0,6764`).

| Skenario Full-Train (30.534 Train) | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | F1-Neg | F1-Net | F1-Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-Train BERT-LSTM-CNN (Weighted CE) | 0.6126 ± 0.0049 | 0.8501 ± 0.0087 | 0.6625 ± 0.0229 | 0.6108 ± 0.0072 | 0.7107 | 0.2166 | 0.9105 |
| Full-Train BERT-LSTM-CNN (Focal Loss) | 0.6108 ± 0.0051 | 0.8445 ± 0.0153 | **0.6703 ± 0.0152** | 0.6093 ± 0.0085 | **0.7179** | 0.2116 | 0.9029 |
| Full-Train BERT-GRU-CNN (Focal Loss) | **0.6163 ± 0.0102** | **0.8526 ± 0.0118** | 0.6666 ± 0.0195 | **0.6206 ± 0.0057** | 0.7058 | **0.2296** | **0.9136** |
| Full-Train GMU Multimodal (Focal Loss) | 0.6013 ± 0.0090 | 0.8349 ± 0.0114 | 0.6688 ± 0.0125 | 0.6021 ± 0.0111 | 0.6951 | 0.2141 | 0.8947 |

### 3. Blok 3: Late Fusion Ensemble vs Intermediate Fusion, Kalibrasi, dan Uji Signifikansi

Penggabungan probabilitas akhir (*Late Fusion* dan *Multi-Model Ensemble*) mengungguli pendekatan fusi menengah. *Late Fusion* antara `BERT-CNN-LSTM` (`w = 0,96`) dan `LightGBM Full` (`w = 0,04`) meraih `Macro-F1 = 0,6235` sebelum kalibrasi dan `0,6311` sesudah kalibrasi. Pemenang akhir berdasarkan validasi silang `5-fold StratifiedGroupKFold` adalah `ensemble_soft_voting` (kombinasi `us_BERT__CNN-LSTM` `0,3999` dan `us_BERT__GRU-CNN` `0,6001`) dengan pengali kalibrasi `[0.55, 0.60, 1.00]`, yang menaikkan `Macro-F1` menjadi **0,6413**, `Weighted-F1` menjadi **0,8691**, `Accuracy` menjadi **0,8535**, serta `F1-Netral` dari `0,2446` ke **0,2658**.

| Skenario Ablasi | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | F1-Neg | F1-Net | F1-Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 02 Tabular-Only (LightGBM US) | 0.3727 ± 0.0046 | 0.5705 ± 0.0055 | 0.5011 ± 0.0083 | 0.4366 ± 0.0019 | 0.3510 | 0.1355 | 0.6317 |
| 02 Tabular-Only (Tabular MLP US) | 0.3923 ± 0.0189 | 0.6218 ± 0.0208 | 0.4870 ± 0.0323 | 0.4261 ± 0.0163 | 0.3456 | 0.1364 | 0.6950 |
| 02 Tabular-Only (LightGBM Full-Train) | 0.4014 ± 0.0049 | 0.6140 ± 0.0073 | 0.5213 ± 0.0096 | 0.4442 ± 0.0024 | 0.3748 | 0.1492 | 0.6802 |
| 01 Teks Saja (Embedding-LSTM-CNN US) | 0.5735 ± 0.0154 | 0.8020 ± 0.0193 | 0.6526 ± 0.0080 | 0.5815 ± 0.0073 | 0.6689 | 0.1916 | 0.8600 |
| 01 Teks Saja (BERT-CNN-LSTM US) | 0.6161 ± 0.0056 | 0.8407 ± 0.0067 | 0.6864 ± 0.0104 | 0.6106 ± 0.0069 | 0.7152 | 0.2360 | 0.8972 |
| 01 Teks Saja (Full-Train BERT-LSTM-CNN Focal) | 0.6108 ± 0.0051 | 0.8445 ± 0.0153 | 0.6703 ± 0.0152 | 0.6093 ± 0.0085 | 0.7179 | 0.2116 | 0.9029 |
| 03 Intermediate (Concat BERT-CNN-LSTM US) | 0.6091 ± 0.0141 | 0.8355 ± 0.0224 | 0.6764 ± 0.0110 | 0.6106 ± 0.0060 | 0.7042 | 0.2303 | 0.8929 |
| 03 Intermediate (GMU BERT-CNN-LSTM US) | 0.6159 ± 0.0135 | 0.8333 ± 0.0118 | 0.6991 ± 0.0134 | 0.6094 ± 0.0084 | 0.7232 | 0.2378 | 0.8868 |
| 03 Intermediate (Full-Train GMU Focal) | 0.6013 ± 0.0090 | 0.8349 ± 0.0114 | 0.6688 ± 0.0125 | 0.6021 ± 0.0111 | 0.6951 | 0.2141 | 0.8947 |
| 04 Late Fusion (Soft Voting Text + LightGBM) | 0.6235 | 0.8480 | 0.6908 | 0.6199 | 0.7314 | 0.2356 | 0.9036 |
| 04 Ensemble (Multi-Model Soft Voting Raw) | 0.6293 | 0.8497 | 0.7011 | **0.6286** | **0.7395** | 0.2446 | 0.9037 |
| 04 Ensemble (Stacking LR Raw) | 0.6100 | 0.8177 | **0.7173** | 0.6262 | 0.7308 | 0.2322 | 0.8669 |
| 05 Final (`ensemble_soft_voting` + Kalibrasi) | **0.6413** | **0.8691** | 0.6818 | **0.6286** | 0.7303 | **0.2658** | **0.9277** |

Pada uji signifikansi statistik di [`results/tables/statistical_significance_tests.csv`](results/tables/statistical_significance_tests.csv), peningkatan dari `Best Ensemble (Raw)` ke `Best Ensemble (Calibrated)` mencatat uji McNemar `p = 0.0000` (`95 vs 18`), begitu pula terhadap `BERT-CNN-LSTM (US)` (`101 vs 21`, `p = 0.0000`, selisih Macro-F1 `+0,0161` dengan 95% CI Bootstrap `[-0.0001, +0.0331]`).

![Efek Kalibrasi Prior-Shift pada Fusion vs Ensemble](results/figures/ensemble_vs_fusion_calibration.png)

![Perbandingan Studi Ablasi 3 Kelas](results/figures/ablation_3class_multimodal.png)

![Confusion Matrix dan Kurva PR Model Final](results/figures/multimodal_3class_cm_prcurve.png)

### 4. Blok 4: Audit Label Noise dan Error Analysis

Pengujian ulang dilakukan pada skenario pelatihan dengan dan tanpa sampel konflik rating dan teks (59 sampel di Train US, 62 di Test). Pada model Concatenate Fusion, tingkat kesalahan di sampel berlabel noise mencapai 62,90%, jauh di atas tingkat kesalahan sampel bersih sebesar 17,86%. Saat `ensemble_soft_voting` terkalibrasi dievaluasi pada Test Set bersih tanpa sampel noise (2.156 ulasan), `Macro-F1` naik dari 0,6413 ke **0,6576** dan `Macro PR-AUC` naik dari 0,6286 ke **0,6595**.

| Skenario Pelatihan (Concatenate Fusion) | Data Uji | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Dengan Sampel Noisy (Train Penuh) | Test Penuh | 0.6091 ± 0.0141 | 0.8355 | 0.6764 | 0.6106 |
| Tanpa Sampel Noisy (Train Bersih) | Test Penuh | 0.6064 ± 0.0133 | 0.8295 | 0.6846 | 0.6106 |
| Dengan Sampel Noisy (Best Run) | Test Bersih (Tanpa Noise) | **0.6333** | **0.8525** | 0.6934 | **0.6504** |
| Tanpa Sampel Noisy (Train Bersih) | Test Bersih (Tanpa Noise) | 0.6225 ± 0.0137 | 0.8405 | **0.6935** | 0.6389 |

## Integrasi Plug-and-Play Backbone Qwen

Notebook sengaja tidak melatih atau mengunduh Qwen di sini karena pelatihan Qwen sedang berlangsung di perangkat terpisah. Agar hasilnya langsung menyatu saat selesai, kontrak partisi sudah diekspor ke [`results/preds/split_contract.npz`](results/preds/split_contract.npz) dan [`results/preds/split_manifest.csv`](results/preds/split_manifest.csv).

Langkah menggabungkan hasil Qwen ke tahap Ensemble dan Kalibrasi:

1. Gunakan indeks `train_bal_idx` / `train_full_idx`, `val_idx`, dan `test_idx` dari `split_contract.npz` (atau kolom `split` pada `split_manifest.csv`) saat melatih dan mengevaluasi Qwen.
2. Simpan probabilitas 3 kelas berurutan `[negatif, netral, positif]` bertipe `float32` dengan nama `val_probs_qwen_<nama_model>.npy` (`shape = (4061, 3)`) dan `test_probs_qwen_<nama_model>.npy` (`shape = (2218, 3)`) ke folder `results/preds/`.
3. Jalankan ulang sel Bagian 8 di [`notebooks/FP_Sentimen_Review.ipynb`](notebooks/FP_Sentimen_Review.ipynb); fungsi `discover_external_backbone_preds` akan mendeteksi file Qwen tersebut dan memasukkannya ke *Soft Voting*, *Stacking*, dan *OOF Calibration* tanpa perlu melatih ulang IndoBERT atau LightGBM.

## Cara Menjalankan

### Menjalankan di Kaggle atau Google Colab (Disarankan)

Notebook mendeteksi lingkungan Kaggle (`IN_KAGGLE`), Google Colab (`IN_COLAB`), dan lokal secara otomatis.

1. Buka [`notebooks/FP_Sentimen_Review.ipynb`](notebooks/FP_Sentimen_Review.ipynb) di Kaggle GPU (P100/T4) atau Google Colab (T4/L4/A100).
2. Di Kaggle, lampirkan dataset yang memuat `raw_dataset.csv`; di Colab, unggah `raw_dataset.csv` atau aktifkan `USE_GOOGLE_DRIVE = True` agar cache dan checkpoint aman di Google Drive.
3. Jalankan seluruh sel secara berurutan; paket tambahan (`optuna`, `transformers`, `wordcloud`, `lightgbm`, dan `scipy`) akan terpasang secara otomatis jika belum tersedia di runtime.

### Menjalankan di Lingkungan Lokal

```bash
git clone https://github.com/Zainwww/FP_DM_3.git
cd FP_DM_3
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/FP_Sentimen_Review.ipynb
```

## Referensi

1. Murfi, H., Syamsyuriani, Gowandi, T., Ardaneswari, G., & Nurrohmah, S. (2024). *BERT-based combination of convolutional and recurrent neural network for Indonesian sentiment analysis*. Applied Soft Computing, 151, 111112. https://doi.org/10.1016/j.asoc.2023.111112 (Preprint: [`docs/references/murfi_2024_2211.05273v1.pdf`](docs/references/murfi_2024_2211.05273v1.pdf))
2. Sari, A. C. (2026). *Dataset Costumer Review Indonesia (Version 1)* [Dataset]. Mendeley Data. https://doi.org/10.17632/74xrbd4vxy.1
3. Christian, W., Adamlu, D., Yu, A., & Suhartono, D. (2025). *Leveraging IndoBERT and DistilBERT for Indonesian Emotion Classification in E-Commerce Reviews*. Procedia Computer Science, 269, 321-330. https://doi.org/10.1016/j.procs.2025.08.284
4. Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). *IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding*. Proceedings of AACL-IJCNLP, 843-857.
5. Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). *Colloquial Indonesian lexicon*. International Conference on Asian Language Processing (IALP), 226-229.

## Lisensi

Kode dan dokumentasi pada repositori ini dirilis di bawah lisensi [MIT](LICENSE). Dataset [`data/raw/raw_dataset.csv`](data/raw/raw_dataset.csv) mengikuti lisensi aslinya, yaitu CC BY 4.0 dari Mendeley Data (Sari, 2026).
