Bahasa: [Indonesia](README.md) | English

# Multimodal sentiment analysis for Indonesian e-commerce reviews (3 classes)

This repository holds the experiment notebook, dataset, progress deck, and evaluation outputs for Group 3's Data Mining final project. The project classifies Indonesian electronics e-commerce reviews into three sentiment classes (negative, neutral, positive) using frozen IndoBERT text representations, hybrid CNN-RNN architectures from Murfi et al. (2024), tabular transaction metadata, full-train imbalance handling, and an ensemble with prior-shift calibration.

Indonesian e-commerce reviews contain informal abbreviations, repeated letters, promotional spam, and mismatches between star ratings and review text. Positive reviews account for 90.09% of the dataset, so overall accuracy hides failures on the two minority classes. Evaluation tracks Macro-F1, Weighted-F1, Balanced Accuracy, and Macro PR-AUC.

## Team members (Group 3)

| No | Full Name | NRP |
| :---: | :--- | :---: |
| 1 | Malfino Muhammad Willianz | `5054251028` |
| 2 | Intifada Afkar Lazain Muhammad | `5054251029` |
| 3 | Prima Surya Nusantara | `5054251036` |
| 4 | Lioneil Diyoel Trystan Tikupadang | `5054251037` |
| 5 | Jordan Sebastian Simatupang | `5054251038` |

## Dataset and preprocessing

The dataset comes from Mendeley Data (Sari, 2026) under a CC BY 4.0 license and contains 203,787 electronics reviews across 15 columns. In the raw data, the class ratio across positive, negative, and neutral reviews is 26.0 : 1.9 : 1.0. Out of all rows, 94,432 lack review text, and many remaining entries repeat due to spam or cross-category duplication.

Preprocessing drops rows without text and restores the original product category (`true_category`) before deduplication to prevent data leakage, leaving 36,813 unique reviews. `reviewTitle` and `reviewContent` are concatenated, cleaned through a seven-stage normalization pipeline using the Colloquial Indonesian Lexicon (Salsabila et al., 2018), and checked for rating-text conflicts flagged as label noise.

The data is split 80/10/10 by `itemId` using Group Split so no product appears in more than one partition (0 `itemId` overlap). All 36,813 unique reviews stay indexed so the notebook can compare two training regimes on the exact same test set: 1:1:1 balanced undersampling on training rows (3,960 samples, 1,320 per class) and full training on all 30,534 training rows. Validation (4,061 samples) and test (2,218 samples) splits keep the original class distribution.

| Split | Total | Negative (0) | Neutral (1) | Positive (2) | Noise Flag | Unique `itemId` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Full (80% Original) | 30,534 | 2,891 | 1,320 | 26,323 | - | 1,088 |
| Train (1:1:1 Undersampled) | 3,960 | 1,320 | 1,320 | 1,320 | 59 | 1,088 |
| Validation (10% Original) | 4,061 | 340 | 203 | 3,518 | 87 | 315 |
| Test (10% Original) | 2,218 | 289 | 110 | 1,819 | 62 | 318 |
| **Unique Total (`df_model`)** | **36,813** | **3,520** | **1,633** | **31,660** | **-** | **1,721** |

## Pipeline and multimodal architecture

```mermaid
flowchart TD
    A["Raw Dataset (203,787 reviews, 15 columns)"] --> B["Drop 94,432 textless rows & restore true_category"]
    B --> C["Deduplicate, 7-stage text normalization + Colloquial Lexicon, & flag label noise"]
    C --> D["80/10/10 Group Split by itemId (0 product overlap)"]
    D --> E["Train US 1:1:1 (3,960) & Train Full (30,534)"]
    D --> F["Val (4,061) & Test (2,218) original distribution + split_contract.npz"]

    E --> G["Text Branch (MAX_LEN = 64)"]
    F --> G
    G --> G1["Frozen IndoBERT_BASE (64 x 768)"]
    G --> G2["Standard Embedding (dim 64 / 100 / 128)"]
    G1 --> H["7 US Architectures (BO 10 trials + 5 runs) & Full-Train (Weighted CE / Focal Loss)"]
    G2 --> H

    E --> J["Tabular Branch (20 features, fit on Train only)"]
    F --> J
    J --> J1["LightGBM (US & Full) + Tabular MLP"]
    J --> J2["Tabular MLP Encoder"]

    H --> K1["Intermediate Fusion: Concatenate & Gated Multimodal Unit (GMU)"]
    J2 --> K1

    H --> K2["Late Fusion & Ensemble (5-fold OOF GroupKFold on Val)"]
    J1 --> K2
    Q["External Plug-in Slot: Qwen Predictions (val_probs_qwen_*.npy & test_probs_qwen_*.npy)"] -.-> K2

    K1 --> L["OOF Prior-Shift / Threshold Calibration"]
    K2 --> L
    L --> M["Macro-F1 Evaluation, Bootstrap & McNemar Tests, t-SNE, & Label Noise Audit"]
```

## Repository structure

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

## Experiment results

All models are trained on Kaggle GPU with Adam (`lr = 1e-3`, up to 50 epochs), Early Stopping (`patience = 5`), per-layer L2 regularization following Table 2 of Murfi et al. (2024), and 10 trials of Bayesian Optimization. Best-run checkpoint selection across five runs uses validation `val_macro_f1` so test evaluation stays free of selection leakage.

### 1. Block 1: comparison of 14 text models (IndoBERT vs Standard Embedding)

IndoBERT beats Standard Embedding on Macro-F1 across all seven architectures by an average of +4.63 percentage points. Among IndoBERT models, `BERT-CNN-LSTM` reaches the highest Macro-F1 and Balanced Accuracy, `BERT-GRU-CNN` leads in Macro PR-AUC, and `BERT-CNN-GRU` leads in Weighted-F1 and Accuracy.

| Representation | Model | Group | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | Accuracy |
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

Full evaluation results and optimal hyperparameters are saved in [`results/tables/paper_evaluation_3class_report.csv`](results/tables/paper_evaluation_3class_report.csv) and [`results/tables/best_hyperparameters_3class.csv`](results/tables/best_hyperparameters_3class.csv).

![Four-metric comparison between IndoBERT and Standard Embedding](results/figures/model_comparison_3class_bert_vs_embedding.png)

![Three-class t-SNE visualization for Standard Embedding and IndoBERT](results/figures/tsne_3class_bert_vs_embedding.png)

### 2. Block 2: full-train (30,534 rows) and intermediate fusion

Training on all 30,534 rows raises tabular LightGBM from `Macro-F1 = 0.3727` (US) to `0.4014` (Full-Train with `class_weight="balanced"`). On text, `Full-Train BERT-GRU-CNN` with Focal Loss reaches `Macro-F1 = 0.6163`, `Weighted-F1 = 0.8526`, and `PR-AUC = 0.6206`. For intermediate multimodal fusion on the undersampled split, Gated Multimodal Unit (`GMU`, `Macro-F1 = 0.6159`, `Balanced Acc = 0.6991`) outperforms Concatenate Fusion (`Macro-F1 = 0.6091`, `Balanced Acc = 0.6764`).

| Full-Train Setup (30,534 Train) | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | F1-Neg | F1-Neu | F1-Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-Train BERT-LSTM-CNN (Weighted CE) | 0.6126 ± 0.0049 | 0.8501 ± 0.0087 | 0.6625 ± 0.0229 | 0.6108 ± 0.0072 | 0.7107 | 0.2166 | 0.9105 |
| Full-Train BERT-LSTM-CNN (Focal Loss) | 0.6108 ± 0.0051 | 0.8445 ± 0.0153 | **0.6703 ± 0.0152** | 0.6093 ± 0.0085 | **0.7179** | 0.2116 | 0.9029 |
| Full-Train BERT-GRU-CNN (Focal Loss) | **0.6163 ± 0.0102** | **0.8526 ± 0.0118** | 0.6666 ± 0.0195 | **0.6206 ± 0.0057** | 0.7058 | **0.2296** | **0.9136** |
| Full-Train GMU Multimodal (Focal Loss) | 0.6013 ± 0.0090 | 0.8349 ± 0.0114 | 0.6688 ± 0.0125 | 0.6021 ± 0.0111 | 0.6951 | 0.2141 | 0.8947 |

### 3. Block 3: late fusion ensemble vs intermediate fusion, calibration, and significance tests

Probability-level blending (Late Fusion and Multi-Model Ensemble) beats intermediate feature fusion. Late Fusion between `BERT-CNN-LSTM` (`w = 0.96`) and `LightGBM Full` (`w = 0.04`) reaches `Macro-F1 = 0.6235` before calibration and `0.6311` after calibration. Across validation folds (5-fold `StratifiedGroupKFold`), `ensemble_soft_voting` (`us_BERT__CNN-LSTM` weight `0.3999` + `us_BERT__GRU-CNN` weight `0.6001`) with OOF calibration multipliers `[0.55, 0.60, 1.00]` ranks highest on validation and reaches **0.6413** Macro-F1, **0.8691** Weighted-F1, and **0.8535** Accuracy on test, lifting `F1-Neutral` from `0.2446` to **0.2658**.

| Ablation Setup | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC | F1-Neg | F1-Neu | F1-Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 02 Tabular-Only (LightGBM US) | 0.3727 ± 0.0046 | 0.5705 ± 0.0055 | 0.5011 ± 0.0083 | 0.4366 ± 0.0019 | 0.3510 | 0.1355 | 0.6317 |
| 02 Tabular-Only (Tabular MLP US) | 0.3923 ± 0.0189 | 0.6218 ± 0.0208 | 0.4870 ± 0.0323 | 0.4261 ± 0.0163 | 0.3456 | 0.1364 | 0.6950 |
| 02 Tabular-Only (LightGBM Full-Train) | 0.4014 ± 0.0049 | 0.6140 ± 0.0073 | 0.5213 ± 0.0096 | 0.4442 ± 0.0024 | 0.3748 | 0.1492 | 0.6802 |
| 01 Text-Only (Embedding-LSTM-CNN US) | 0.5735 ± 0.0154 | 0.8020 ± 0.0193 | 0.6526 ± 0.0080 | 0.5815 ± 0.0073 | 0.6689 | 0.1916 | 0.8600 |
| 01 Text-Only (BERT-CNN-LSTM US) | 0.6161 ± 0.0056 | 0.8407 ± 0.0067 | 0.6864 ± 0.0104 | 0.6106 ± 0.0069 | 0.7152 | 0.2360 | 0.8972 |
| 01 Text-Only (Full-Train BERT-LSTM-CNN Focal) | 0.6108 ± 0.0051 | 0.8445 ± 0.0153 | 0.6703 ± 0.0152 | 0.6093 ± 0.0085 | 0.7179 | 0.2116 | 0.9029 |
| 03 Intermediate (Concat BERT-CNN-LSTM US) | 0.6091 ± 0.0141 | 0.8355 ± 0.0224 | 0.6764 ± 0.0110 | 0.6106 ± 0.0060 | 0.7042 | 0.2303 | 0.8929 |
| 03 Intermediate (GMU BERT-CNN-LSTM US) | 0.6159 ± 0.0135 | 0.8333 ± 0.0118 | 0.6991 ± 0.0134 | 0.6094 ± 0.0084 | 0.7232 | 0.2378 | 0.8868 |
| 03 Intermediate (Full-Train GMU Focal) | 0.6013 ± 0.0090 | 0.8349 ± 0.0114 | 0.6688 ± 0.0125 | 0.6021 ± 0.0111 | 0.6951 | 0.2141 | 0.8947 |
| 04 Late Fusion (Soft Voting Text + LightGBM) | 0.6235 | 0.8480 | 0.6908 | 0.6199 | 0.7314 | 0.2356 | 0.9036 |
| 04 Ensemble (Multi-Model Soft Voting Raw) | 0.6293 | 0.8497 | 0.7011 | **0.6286** | **0.7395** | 0.2446 | 0.9037 |
| 04 Ensemble (Stacking LR Raw) | 0.6100 | 0.8177 | **0.7173** | 0.6262 | 0.7308 | 0.2322 | 0.8669 |
| 05 Final (`ensemble_soft_voting` + Calibration) | **0.6413** | **0.8691** | 0.6818 | **0.6286** | 0.7303 | **0.2658** | **0.9277** |

Statistical significance checks in [`results/tables/statistical_significance_tests.csv`](results/tables/statistical_significance_tests.csv) confirm McNemar significance for calibrated `ensemble_soft_voting` over both raw `ensemble_soft_voting` (`95 vs 18`, `p = 0.0000`) and single-model `BERT-CNN-LSTM (US)` (`101 vs 21`, `p = 0.0000`, Macro-F1 gain `+0.0161`, 95% bootstrap CI `[-0.0001, +0.0331]`).

![Prior-shift calibration effect across fusion and ensemble setups](results/figures/ensemble_vs_fusion_calibration.png)

![Three-class ablation comparison](results/figures/ablation_3class_multimodal.png)

![Confusion matrix and PR curves of the final calibrated ensemble](results/figures/multimodal_3class_cm_prcurve.png)

### 4. Block 4: label noise audit and error analysis

Experiments compare training with and without samples flagged for rating-text conflicts (59 samples in Train US, 62 in Test). On the Concatenate Fusion model, error rate reaches 62.90% on noisy-labeled rows compared to 17.86% on clean rows. Evaluating calibrated `ensemble_soft_voting` on the clean 2,156-sample test subset raises Macro-F1 from 0.6413 to **0.6576** and Macro PR-AUC from 0.6286 to **0.6595**.

| Training Setup (Concatenate Fusion) | Test Split | Macro-F1 | Weighted-F1 | Balanced Acc | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| With Noisy Samples (Full Train) | Full Test | 0.6091 ± 0.0141 | 0.8355 | 0.6764 | 0.6106 |
| Without Noisy Samples (Clean Train) | Full Test | 0.6064 ± 0.0133 | 0.8295 | 0.6846 | 0.6106 |
| With Noisy Samples (Best Run) | Clean Test (No Noise) | **0.6333** | **0.8525** | 0.6934 | **0.6504** |
| Without Noisy Samples (Clean Train) | Clean Test (No Noise) | 0.6225 ± 0.0137 | 0.8405 | **0.6935** | 0.6389 |

## Plug-and-play Qwen backbone integration

This repository omits Qwen training and weights because Qwen is training on a separate device. Partition indices are exported to [`results/preds/split_contract.npz`](results/preds/split_contract.npz) and [`results/preds/split_manifest.csv`](results/preds/split_manifest.csv) so external predictions drop straight into the ensemble.

Steps to plug Qwen outputs into Ensemble and Calibration:

1. Train and evaluate Qwen using `train_bal_idx` / `train_full_idx`, `val_idx`, and `test_idx` from `split_contract.npz` (or the `split` column in `split_manifest.csv`).
2. Save 3-class probabilities ordered `[negatif, netral, positif]` in `float32` as `val_probs_qwen_<model_name>.npy` (`shape = (4061, 3)`) and `test_probs_qwen_<model_name>.npy` (`shape = (2218, 3)`) inside `results/preds/`.
3. Re-run Section 8 in [`notebooks/FP_Sentimen_Review.ipynb`](notebooks/FP_Sentimen_Review.ipynb). `discover_external_backbone_preds` detects the Qwen files automatically and folds them into Soft Voting, Stacking, and OOF Calibration without retraining IndoBERT or LightGBM.

## How to run

### Running on Kaggle or Google Colab (recommended)

The notebook detects Kaggle (`IN_KAGGLE`), Google Colab (`IN_COLAB`), and local environments automatically.

1. Open [`notebooks/FP_Sentimen_Review.ipynb`](notebooks/FP_Sentimen_Review.ipynb) on Kaggle GPU (P100/T4) or Google Colab (T4/L4/A100).
2. On Kaggle, attach a dataset containing `raw_dataset.csv`; on Colab, upload `raw_dataset.csv` or set `USE_GOOGLE_DRIVE = True` so caches and checkpoints persist on Google Drive.
3. Run all cells in order. Missing packages (`optuna`, `transformers`, `wordcloud`, `lightgbm`, and `scipy`) are installed automatically if absent from the runtime.

### Running locally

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

## References

1. Murfi, H., Syamsyuriani, Gowandi, T., Ardaneswari, G., & Nurrohmah, S. (2024). *BERT-based combination of convolutional and recurrent neural network for Indonesian sentiment analysis*. Applied Soft Computing, 151, 111112. https://doi.org/10.1016/j.asoc.2023.111112 (Preprint: [`docs/references/murfi_2024_2211.05273v1.pdf`](docs/references/murfi_2024_2211.05273v1.pdf))
2. Sari, A. C. (2026). *Dataset Costumer Review Indonesia (Version 1)* [Dataset]. Mendeley Data. https://doi.org/10.17632/74xrbd4vxy.1
3. Christian, W., Adamlu, D., Yu, A., & Suhartono, D. (2025). *Leveraging IndoBERT and DistilBERT for Indonesian Emotion Classification in E-Commerce Reviews*. Procedia Computer Science, 269, 321-330. https://doi.org/10.1016/j.procs.2025.08.284
4. Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). *IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding*. Proceedings of AACL-IJCNLP, 843-857.
5. Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). *Colloquial Indonesian lexicon*. International Conference on Asian Language Processing (IALP), 226-229.

## License

Code and documentation in this repository are released under the [MIT](LICENSE) license. The dataset [`data/raw/raw_dataset.csv`](data/raw/raw_dataset.csv) keeps its original CC BY 4.0 license from Mendeley Data (Sari, 2026).
