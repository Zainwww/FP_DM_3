# Analisis Sentimen Multimodal Ulasan E-Commerce Berbahasa Indonesia (3 Kelas)

Repositori ini memuat kode eksperimen, dataset, dokumen progres, serta hasil evaluasi proyek akhir mata kuliah Penambangan Data dari Kelompok 3. Proyek tersebut mengembangkan klasifikasi sentimen 3 kelas (negatif, netral, positif) pada ulasan produk elektronik e-commerce berbahasa Indonesia dengan memadukan representasi teks IndoBERT, arsitektur hibrida CNN-RNN yang mengacu pada Murfi et al. (2024), dan fitur tabular metadata transaksi lewat Concatenate Fusion.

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

Pembagian data memakai Group Split 80/10/10 berbasis `itemId` agar tidak ada produk yang muncul bersamaan di himpunan latih, validasi, dan uji (0 overlap `itemId`). Undersampling seimbang 1:1:1 hanya diterapkan pada data latih sehingga diperoleh 3.960 sampel latih (1.320 per kelas). Data validasi (4.061 sampel) dan data uji (2.218 sampel) dipertahankan pada distribusi aslinya supaya angka pengujian mencerminkan kondisi nyata.

| Split | Total | Negatif (0) | Netral (1) | Positif (2) | Noise Flag | `itemId` Unik |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (1:1:1 Undersampled) | 3.960 | 1.320 | 1.320 | 1.320 | 59 | 1.088 |
| Validation (10% Asli) | 4.061 | 340 | 203 | 3.518 | 87 | 315 |
| Test (10% Asli) | 2.218 | 289 | 110 | 1.819 | 62 | 318 |
| **Total Subset Aktif** | **10.239** | **1.949** | **1.633** | **6.657** | **208** | **1.721** |

## Alur Pipeline dan Arsitektur Multimodal

Diagram alir berikut merangkum tahapan eksperimen dari data mentah hingga evaluasi akhir, termasuk dua cabang pemrosesan yang bertemu pada tahap Concatenate Fusion.

```mermaid
flowchart TD
    A["Raw Dataset (203.787 ulasan, 15 kolom)"] --> B["Filter 94.432 baris tanpa teks & pulihkan true_category"]
    B --> C["Deduplikasi, normalisasi teks 7 tahap + Colloquial Lexicon, & flag label noise"]
    C --> D["Group Split 80/10/10 berbasis itemId (0 product overlap)"]
    D --> E["Train: Undersampling 1:1:1 (3.960 sampel)"]
    D --> F["Val (4.061) & Test (2.218) distribusi asli"]

    E --> G["Cabang Teks (MAX_LEN = 64)"]
    F --> G
    G --> G1["IndoBERT_BASE feature-based (64 x 768)"]
    G --> G2["Standard Embedding (dim 64 / 100 / 128)"]
    G1 --> H["7 Arsitektur: CNN, LSTM, GRU, CNN-LSTM, LSTM-CNN, CNN-GRU, GRU-CNN"]
    G2 --> H
    H --> I["Bayesian Optimization (10 trials) & 5 Runs"]

    E --> J["Cabang Tabular (20 fitur, fit ketat di Train)"]
    F --> J
    J --> J1["Baseline Tabular-Only (LightGBM & Tabular MLP)"]
    J --> J2["Tabular MLP Encoder"]

    I --> K["Model Teks Terbaik: BERT-LSTM-CNN"]
    K --> L["Concatenate Fusion (Teks + Tabular)"]
    J2 --> L
    L --> M["Klasifikasi 3 Kelas: Negatif, Netral, Positif"]
    M --> N["Evaluasi Macro-F1, t-SNE, Studi Ablasi, & Audit Label Noise"]
```

## Struktur Repositori

```text
FP_DM_3/
├── README.md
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
    │   ├── ablation_3class_multimodal.png
    │   └── multimodal_3class_cm_prcurve.png
    └── tables/
        ├── paper_evaluation_3class_report.csv
        ├── best_hyperparameters_3class.csv
        ├── ablation_3class_summary.csv
        └── audit_label_noise_comparison.csv
```

## Ringkasan Hasil Eksperimen

Seluruh skenario dilatih dengan Adam (`lr = 1e-3`, `batch_size = 32`, maksimum 50 epoch), Early Stopping (`patience = 5`), regularisasi L2 per lapisan sesuai Tabel 2 Murfi et al. (2024), serta Bayesian Optimization sebanyak 10 trial. Setiap model dijalankan 5 kali untuk memperoleh nilai rata-rata dan simpangan baku pada data uji.

### 1. Perbandingan 14 Model Teks (IndoBERT vs Standard Embedding)

IndoBERT unggul atas Standard Embedding pada Macro-F1 di seluruh 7 arsitektur dengan selisih rata-rata +4,83 poin persen. Pada kelompok model berbasis IndoBERT, `BERT-LSTM-CNN` mencatat Macro-F1 dan Balanced Accuracy tertinggi, sementara `BERT-GRU-CNN` unggul pada Weighted-F1 dan Macro PR-AUC.

| Representasi | Model | Kelompok | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BERT | **LSTM-CNN** | Hybrid | **0.6170 ± 0.0080** | 0.8376 ± 0.0131 | **0.6943 ± 0.0087** | 0.6146 ± 0.0029 | 0.8023 ± 0.0207 |
| BERT | CNN-LSTM | Hybrid | 0.6161 ± 0.0056 | 0.8407 ± 0.0067 | 0.6864 ± 0.0104 | 0.6106 ± 0.0069 | 0.8078 ± 0.0101 |
| BERT | GRU-CNN | Hybrid | 0.6141 ± 0.0117 | **0.8437 ± 0.0110** | 0.6748 ± 0.0131 | **0.6194 ± 0.0034** | 0.8142 ± 0.0217 |
| BERT | GRU | Single | 0.6116 ± 0.0093 | 0.8406 ± 0.0064 | 0.6783 ± 0.0140 | 0.6080 ± 0.0090 | 0.8088 ± 0.0107 |
| BERT | CNN-GRU | Hybrid | 0.6111 ± 0.0088 | 0.8415 ± 0.0097 | 0.6778 ± 0.0216 | 0.6158 ± 0.0110 | **0.8148 ± 0.0167** |
| BERT | CNN | Single | 0.6062 ± 0.0198 | 0.8301 ± 0.0247 | 0.6812 ± 0.0258 | 0.6158 ± 0.0093 | 0.7944 ± 0.0403 |
| BERT | LSTM | Single | 0.6005 ± 0.0110 | 0.8268 ± 0.0122 | 0.6801 ± 0.0111 | 0.6028 ± 0.0080 | 0.7884 ± 0.0173 |
| Embedding | CNN-GRU | Hybrid | 0.5775 ± 0.0271 | 0.8105 ± 0.0282 | 0.6435 ± 0.0279 | 0.5757 ± 0.0148 | 0.7674 ± 0.0430 |
| Embedding | LSTM-CNN | Hybrid | 0.5767 ± 0.0108 | 0.8024 ± 0.0191 | 0.6592 ± 0.0138 | 0.5816 ± 0.0075 | 0.7557 ± 0.0299 |
| Embedding | GRU-CNN | Hybrid | 0.5692 ± 0.0131 | 0.8011 ± 0.0228 | 0.6489 ± 0.0141 | 0.5742 ± 0.0077 | 0.7564 ± 0.0385 |
| Embedding | LSTM | Single | 0.5655 ± 0.0107 | 0.7979 ± 0.0099 | 0.6485 ± 0.0119 | 0.5781 ± 0.0065 | 0.7522 ± 0.0152 |
| Embedding | CNN | Single | 0.5555 ± 0.0045 | 0.7788 ± 0.0129 | 0.6446 ± 0.0148 | 0.5743 ± 0.0042 | 0.7233 ± 0.0212 |
| Embedding | GRU | Single | 0.5507 ± 0.0140 | 0.7947 ± 0.0312 | 0.6126 ± 0.0292 | 0.5665 ± 0.0094 | 0.7509 ± 0.0548 |
| Embedding | CNN-LSTM | Hybrid | 0.5434 ± 0.0133 | 0.7801 ± 0.0188 | 0.6237 ± 0.0238 | 0.5639 ± 0.0119 | 0.7295 ± 0.0273 |

Tabel lengkap beserta hyperparameter optimal per model tersimpan di [`results/tables/paper_evaluation_3class_report.csv`](results/tables/paper_evaluation_3class_report.csv) dan [`results/tables/best_hyperparameters_3class.csv`](results/tables/best_hyperparameters_3class.csv).

![Perbandingan 4 Metrik Prioritas IndoBERT vs Standard Embedding](results/figures/model_comparison_3class_bert_vs_embedding.png)

![Visualisasi t-SNE 3 Kelas Standard Embedding vs IndoBERT](results/figures/tsne_3class_bert_vs_embedding.png)

### 2. Studi Ablasi 3 Modalitas (Teks, Tabular, Multimodal)

Studi ablasi membandingkan tiga konfigurasi input pada himpunan uji yang sama: fitur tabular saja (LightGBM dan Tabular MLP), teks saja (`Embedding-CNN-GRU` dan `BERT-LSTM-CNN`), serta gabungan multimodal (`BERT-LSTM-CNN + Tabular MLP` lewat Concatenate Fusion).

| Skenario Ablasi | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | F1-Neg | F1-Net | F1-Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 02 Tabular-Only (LightGBM) | 0.3741 ± 0.0000 | 0.5693 ± 0.0000 | 0.5085 ± 0.0000 | 0.4339 ± 0.0000 | 0.3488 | 0.1435 | 0.6301 |
| 02 Tabular-Only (Tabular MLP) | 0.3923 ± 0.0189 | 0.6218 ± 0.0208 | 0.4870 ± 0.0323 | 0.4261 ± 0.0163 | 0.3456 | 0.1364 | 0.6950 |
| 01 Teks Saja (Embedding-CNN-GRU) | 0.5775 ± 0.0271 | 0.8105 ± 0.0282 | 0.6435 ± 0.0279 | 0.5757 ± 0.0148 | 0.6694 | 0.1930 | 0.8702 |
| 01 Teks Saja (BERT-LSTM-CNN) | **0.6170 ± 0.0080** | **0.8376 ± 0.0131** | **0.6943 ± 0.0087** | 0.6146 ± 0.0029 | **0.7236** | **0.2353** | **0.8922** |
| 03 Multimodal (BERT-LSTM-CNN + Tabular MLP) | 0.6043 ± 0.0032 | 0.8258 ± 0.0057 | 0.6871 ± 0.0088 | **0.6172 ± 0.0045** | 0.7082 | 0.2238 | 0.8809 |

Fitur tabular saja sudah mampu menangkap sinyal sentimen di atas tebakan acak 3 kelas (`Macro-F1 = 0,3923`), tetapi masih tertinggal jauh dari cabang teks. Ketika keduanya digabung lewat Concatenate Fusion, Macro PR-AUC naik tipis (+0,26 poin persen) dan varians antar-run mengecil (`std = 0,0032`), sedangkan Macro-F1 turun 1,27 poin persen dibandingkan model teks saja. Kelas netral tetap menjadi kelas paling sulit dengan F1 di kisaran 0,22 sampai 0,24.

![Perbandingan Studi Ablasi 3 Kelas](results/figures/ablation_3class_multimodal.png)

![Confusion Matrix dan Kurva PR Multimodal](results/figures/multimodal_3class_cm_prcurve.png)

### 3. Audit Label Noise dan Error Analysis

Pengujian dilakukan pada skenario pelatihan dengan dan tanpa sampel berindikasi label noise (59 sampel di Train, 62 sampel di Test). Dari total 445 kesalahan prediksi model multimodal pada Test Set penuh (20,06%), tingkat kesalahan pada sampel berlabel noise mencapai 64,52%, jauh di atas tingkat kesalahan pada sampel non-noise sebesar 18,78%. Saat diuji pada Test Set bersih tanpa konflik rating dan teks (2.156 sampel), Macro-F1 naik ke 0,6235 dan Macro PR-AUC meningkat hingga 0,6530.

| Skenario Pelatihan | Data Uji | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Dengan Sampel Noisy (Train Penuh) | Test Penuh | 0.6043 ± 0.0032 | 0.8258 | 0.6871 | 0.6172 |
| Tanpa Sampel Noisy (Train Bersih) | Test Penuh | 0.6034 ± 0.0121 | 0.8250 | 0.6820 | 0.6190 |
| Dengan Sampel Noisy (Best Run) | Test Bersih (Tanpa Noise) | **0.6235** | **0.8451** | 0.6899 | 0.6487 |
| Tanpa Sampel Noisy (Train Bersih) | Test Bersih (Tanpa Noise) | 0.6199 ± 0.0118 | 0.8365 | **0.6916** | **0.6530** |

## Cara Menjalankan

### Menjalankan di Google Colab (Disarankan)

Notebook dirancang untuk berjalan optimal di Google Colab dengan akselerator GPU (T4, L4, atau A100).

1. Buka file [`notebooks/FP_Sentimen_Review.ipynb`](notebooks/FP_Sentimen_Review.ipynb) di Google Colab.
2. Aktifkan GPU melalui menu `Runtime` -> `Change runtime type` -> `T4 GPU`.
3. Unggah `data/raw/raw_dataset.csv` ke sesi Colab atau aktifkan `USE_GOOGLE_DRIVE = True` pada sel konfigurasi agar dataset dan checkpoint tersimpan di Google Drive.
4. Jalankan seluruh sel secara berurutan; paket tambahan (`optuna`, `transformers`, `wordcloud`, dan `lightgbm`) akan terpasang secara otomatis jika belum tersedia di runtime.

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
