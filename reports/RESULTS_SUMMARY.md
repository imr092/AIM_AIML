# Verified Results Summary — eCommerce Product Recommendation Capstone

> Every metric, count, table, and chart below is generated directly from live execution of `src/pipeline.py` on the real UCI Online Retail dataset (`random_seed = 42`, runtime = `39.03s`).

---

## 1. Dataset Source, Citation & Cleaning Audit

- **Dataset**: UCI Online Retail Dataset
- **Exact Source URL**: `https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx`
- **Academic Citation**: Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. Journal of Database Marketing & Customer Strategy Management, 19(3), 197-208.
- **Date Span**: `2010-12-01 08:26:00` to `2011-12-09 12:50:00`

| Metric | Value |
|---|---:|
| Raw Transaction Rows | 541,909 |
| Raw Columns | 8 |
| Missing `CustomerID` Rows Removed | 135,080 (24.93%) |
| Missing `Description` Rows (raw) | 1,454 |
| Cancelled Invoices (`InvoiceNo` starting with `C`) | 9,288 |
| Non-Product StockCodes (`POST`, `DOT`, `M`, `BANK CHARGES`, etc.) | 2,995 |
| Non-Positive `Quantity` Rows (raw) | 10,624 |
| Non-Positive `UnitPrice` Rows (raw) | 2,517 |
| Exact Duplicates Removed (post-filter) | 5,187 |
| **Cleaned Transaction Rows Retained** | **391,150 (72.18%)** |
| Unique Customers | 4,334 |
| Unique Products (`StockCode`) | 3,659 |
| Unique Invoices (Orders) | 18,402 |
| Unique Countries | 37 (UK share: 89.19%) |
| Cleaned Gross Revenue (GBP) | £8,737,227.64 |
| Quantity 99.5th Pct Cap (Winsorized Rows) | 200 units (1,705 rows) |
| UnitPrice 99.5th Pct Cap (Winsorized Rows) | £16.95 (793 rows) |

### Data Dictionary

| Variable | Role | Type | Unit | Raw Missing | Allowed Values / Notes |
|---|---|---|---|---:|---|
| `InvoiceNo` | Identifier | Nominal (String) | N/A | 0 | 6-digit integer string; prefix 'C' denotes cancellation (removed in cleaning) |
| `StockCode` | Item ID | Nominal (String) | N/A | 0 | 5-digit product code with optional letter suffix (regex ^\d{5}[A-Za-z]*$) |
| `Description` | Text Feature | Text (String) | N/A | 1,454 | Non-empty uppercase English product name |
| `Quantity` | Numeric Feature | Discrete Integer | Units per line item | 0 | Positive integers (>0); winsorized at 99.5th pct (200) for feature aggregation |
| `InvoiceDate` | Temporal Index | Datetime (Timestamp) | YYYY-MM-DD HH:MM:SS | 0 | 2010-12-01 08:26:00 to 2011-12-09 12:50:00 |
| `UnitPrice` | Numeric Feature | Continuous Float | GBP (£) | 0 | Positive float (>0); winsorized at 99.5th pct (£16.95) for feature aggregation |
| `CustomerID` | User ID | Nominal (Integer ID) | N/A | 135,080 | 5-digit integer customer identifier (non-null required for personalization) |
| `Country` | Sensitive / Geographic Attribute | Nominal (String) | N/A | 0 | 37 countries (89.2% United Kingdom, 10.8% International) |
| `TotalPrice` | Derived Feature | Continuous Float | GBP (£) | 0 | Quantity * UnitPrice (> 0) |
| `Target (y)` | Supervised Label | Binary Integer | {0, 1} | 0 | 1 = user purchased candidate item in future target window; 0 = not purchased |

---

## 2. Zero-Leakage Rolling Temporal Split & Candidate Pools

- **Training Window**: Features computed strictly on `< 2011-09-01` (223,127 rows, 3,314 users, 3,388 items) → Target labels from `2011-09-01` to `2011-10-31` (1,477 returning users, 147,700 candidate pairs, 15,706 positives = `10.63%`).
- **Held-Out Test Window**: Features computed strictly on `< 2011-11-01` (311,248 rows, 3,970 users, 3,607 items) → Ground-truth labels from `2011-11-01` to `2011-12-09` (1,540 returning users, 154,000 candidate pairs, 15,964 positives = `10.37%`).
- **Two-Stage Architecture**: Stage-1 retrieval constructs an `M = 100` candidate pool per user strictly from historical repeat, Item-KNN, TruncatedSVD, TF-IDF, and Popularity signals (zero test-target peeking). Stage-2 re-rankers score all 25 engineered features.

---

## 3. Feature Selection, PCA & t-SNE Segmentation

- **Sample Size (Feature Selection & PCA)**: `n = 30,000` training candidate pairs across 25 engineered features.
- **PCA**: `11` components capture **90%** of variance; `14` components capture **95%** of variance (`PC1 = 26.5%`, `PC2 = 22.11%`).
- **Customer RFM Clustering & t-SNE**: `n = 2,000` customers, K-Means (`K = 4`) achieved **Silhouette Score = `0.3014`**.

### Top 10 Features (Filter vs. Embedded)

| Rank | Feature | Mutual Info (Filter) | RF Importance (Embedded) | L1 |Coef| (Embedded) | Combined Norm Score |
|---:|---|---:|---:|---:|---:|
| 1 | `ui_days_since_last_buy` | 0.0667 | 0.1319 | 0.3962 | 0.8905 |
| 2 | `ui_prev_bought_count` | 0.0597 | 0.1607 | 0.2885 | 0.8385 |
| 3 | `ui_prev_qty_log` | 0.0541 | 0.1204 | 0.2331 | 0.6871 |
| 4 | `ui_svd_score` | 0.0481 | 0.1357 | 0.1518 | 0.6307 |
| 5 | `item_total_revenue_log` | 0.0186 | 0.0262 | 0.4638 | 0.4794 |
| 6 | `item_recency_days` | 0.0132 | 0.0226 | 0.4656 | 0.4461 |
| 7 | `ui_item_knn_score` | 0.0331 | 0.0496 | 0.1781 | 0.3961 |
| 8 | `user_avg_unit_price` | 0.0398 | 0.0248 | 0.1639 | 0.3676 |
| 9 | `user_recency_days` | 0.0432 | 0.0221 | 0.1464 | 0.3666 |
| 10 | `user_monetary_log` | 0.0432 | 0.0277 | 0.1060 | 0.3494 |

---

## 4. Model Comparison (All 9 Models on Identical 1,540 Held-Out Test Users)

### Top-10 Ranking & Beyond-Accuracy Metrics

| Model | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 | Catalog Coverage@10 | Long-Tail Share@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | 0.3078 | 0.1696 | **0.3588** | 0.2428 | 82.73% | 41.11% | 12.54% |
| XGBoost | 0.3064 | 0.1695 | 0.3571 | 0.2418 | 82.66% | 41.34% | 12.94% |
| Random Forest | 0.3056 | 0.1696 | 0.3553 | 0.2416 | 82.60% | 40.09% | 9.54% |
| Logistic Regression | 0.2997 | 0.1655 | 0.3487 | 0.2367 | 80.65% | 37.70% | 10.97% |
| Decision Tree | 0.2827 | 0.1556 | 0.3261 | 0.2138 | 81.36% | 44.64% | 12.14% |
| TruncatedSVD MF | 0.2333 | 0.1117 | 0.2709 | 0.1715 | 72.40% | 11.42% | 0.45% |
| Content-Based (TF-IDF) | 0.1589 | 0.0881 | 0.1893 | 0.1122 | 58.51% | 53.23% | 39.74% |
| Item-KNN CF | 0.1651 | 0.0723 | 0.1789 | 0.1047 | 57.47% | 24.95% | 5.45% |
| Popularity Baseline | 0.0844 | 0.0315 | 0.0920 | 0.0398 | 48.77% | 2.05% | 0.00% |

- **Best Model**: **LightGBM** (`NDCG@10 = 0.3588`, `+290.0%` relative lift over Popularity Baseline `0.0920` and `+32.4%` over TruncatedSVD `0.2709`).

### Supervised Classification & Overfitting Audit

| Supervised Model | Test ROC-AUC | Train ROC-AUC | AUC Gap | Test PR-AUC | Optimal F1 | Opt. Threshold | Test Log-Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | **0.8260** | 0.8849 | 0.0589 | 0.3845 | 0.4192 | 0.2283 | 0.2646 |
| XGBoost | 0.8254 | 0.8964 | 0.0710 | 0.3816 | 0.4163 | 0.2238 | 0.2653 |
| Random Forest | 0.8241 | 0.8865 | 0.0624 | 0.3805 | 0.4175 | 0.2477 | 0.2651 |
| Logistic Regression | 0.8150 | 0.8233 | 0.0083 | 0.3685 | 0.4120 | 0.2073 | 0.2714 |
| Decision Tree | 0.8037 | 0.8392 | 0.0355 | 0.3461 | 0.3941 | 0.1646 | 0.2777 |

---

## 5. Explainability Findings (SHAP, LIME, PDP & ICE)

- **Explained Model**: `LightGBM` (`SHAP sample n = 2,000`, `PDP/ICE sample n = 1,500`).
- **Top 2 Continuous Features for PDP & ICE**: `ui_prev_bought_count`, `ui_svd_score`.
- **Local Example Explained (SHAP Waterfall + LIME)**: Customer `12415` → Item `22629` (`Predicted P = 0.5836`, `True y = 1`).

### Top 10 Global SHAP Features

| Rank | Feature | Mean |SHAP| (n=2,000) |
|---:|---|---:|
| 1 | `ui_prev_bought_count` | 0.5074 |
| 2 | `ui_svd_score` | 0.3795 |
| 3 | `item_recency_days` | 0.3104 |
| 4 | `ui_prev_qty_log` | 0.2339 |
| 5 | `ui_days_since_last_buy` | 0.1557 |
| 6 | `user_tenure_days` | 0.1502 |
| 7 | `ui_content_tfidf_score` | 0.1484 |
| 8 | `ui_item_knn_score` | 0.1392 |
| 9 | `user_avg_basket_size` | 0.1174 |
| 10 | `user_recency_days` | 0.1118 |

---

## 6. Bias & Fairness Audit + Real Post-Processing Mitigations

### Before vs. After Mitigation Summary

| Audit Dimension | Mitigation Applied | DPD Before | DPD After | DIR Before | DIR After | EOD Before | EOD After |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic Market (UK vs. Intl) | Group Threshold Calibration | 0.0276 | 0.0000 | 0.7790 | 1.0000 | 0.0496 | 0.0168 |
| Spending Tier (Low / Mid / High) | Group Threshold Calibration | 0.1425 | 0.0000 | 0.1021 | 1.0000 | 0.3949 | 0.0303 |
| User Tenure (New vs. Repeat) | Group Threshold Calibration | 0.0999 | 0.0000 | 0.1744 | 1.0000 | 0.3414 | 0.0476 |
| Item Popularity (Head vs. Long-Tail) | Popularity Debiasing (alpha=0.35) | 0.0796 | 0.0689 | 0.3288 | 0.4065 | 0.2009 | 0.1630 |

### Per-Group Baseline Audit Breakdown (Before Mitigation)

| Dimension | Group | Users | Candidate Pairs | True Pos Rate | Selection Rate | TPR | FPR | NDCG@10 | Recall@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geographic Market (UK vs. Intl) | International | 150 | 15,000 | 10.07% | 12.49% | 0.4295 | 0.0908 | 0.3589 | 0.1697 |
| Geographic Market (UK vs. Intl) | UK | 1,390 | 139,000 | 10.40% | 9.73% | 0.3799 | 0.0645 | 0.3588 | 0.1696 |
| Spending Tier (Low / Mid / High) | High | 805 | 80,500 | 13.28% | 15.87% | 0.4957 | 0.1071 | 0.4262 | 0.1715 |
| Spending Tier (Low / Mid / High) | Low | 292 | 29,200 | 5.47% | 1.62% | 0.1008 | 0.0113 | 0.2570 | 0.1760 |
| Spending Tier (Low / Mid / High) | Mid | 443 | 44,300 | 8.30% | 4.85% | 0.1849 | 0.0361 | 0.3035 | 0.1618 |
| User Tenure (New vs. Repeat) | New/Single-Order | 324 | 32,400 | 6.64% | 2.11% | 0.0892 | 0.0162 | 0.2521 | 0.1505 |
| User Tenure (New vs. Repeat) | Repeat | 1,216 | 121,600 | 11.36% | 12.10% | 0.4306 | 0.0814 | 0.3872 | 0.1747 |
| Item Popularity (Head vs. Long-Tail) | Head (Top 20%) | 1,540 | 117,977 | 11.42% | 11.86% | 0.4159 | 0.0803 | 0.3588 | 0.1696 |
| Item Popularity (Head vs. Long-Tail) | Long-Tail (Bottom 80%) | 1,540 | 36,023 | 6.91% | 3.90% | 0.2150 | 0.0259 | 0.3588 | 0.1696 |

### Accuracy vs. Diversity Trade-off (Popularity-Debiased Re-Ranking, `alpha = 0.35`)

| Metric | Baseline LightGBM | Popularity-Debiased LightGBM | Delta |
|---|---:|---:|---:|
| NDCG@10 | 0.3588 | 0.3548 | -0.0040 (-1.11%) |
| Precision@10 | 0.3078 | 0.3053 | -0.0025 |
| Recall@10 | 0.1696 | 0.1677 | -0.0019 |
| Hit Rate@10 | 82.73% | 82.53% | -0.20 pp |
| **Catalog Coverage@10** | **41.11%** | **44.14%** | **+3.03 pp** |
| **Long-Tail Share@10** | **12.54%** | **15.16%** | **+2.62 pp (+20.9% rel.)** |

---

## 7. Step 8 (FastAPI Deployment & CI) & Step 9 (GenAI Assistant) Verification

- **Pytest Suite**: `5 / 5` tests passed (`tests/test_capstone.py`).
- **FastAPI `/health`**: `{"status":"ok","best_model":"LightGBM","n_known_users":3970,"n_catalog_items":3607}`
- **FastAPI `/recommend/12415?top_k=3&debias=false`**: Top-1 SKU `22423` (REGENCY CAKESTAND 3 TIER, `P = 0.6995`).
- **FastAPI `/recommend/12415?top_k=3&debias=true`**: Top-1 SKU `22699` (ROSES REGENCY TEACUP AND SAUCER, `final_score = 0.6897`).
- **FastAPI `/explain` Natural-Language Output**:
  > Recommended 'REGENCY CAKESTAND 3 TIER' (SKU 22423) for Customer 12415 with an estimated next-window purchase probability of 69.9%. Key model drivers: Historical repeat purchases: 5 prior order(s); Item-KNN collaborative affinity: 3.912; TruncatedSVD latent match: 2.413; TF-IDF content similarity: 0.127; Item popularity percentile: 100.0%.
- **GenAI Auto-EDA Summary (`mode = deterministic_fallback`)**:

- **Dataset Scale & Retention**: Starting from 541,909 raw transaction lines (2010-12-01 to 2011-12-09), data hygiene removed 135,080 guest rows without CustomerID, 9,288 cancellations, 2,995 non-SKU fee lines, and 5,187 duplicates, retaining 391,150 valid transactions (72.18%).
- **Catalog & Customer Footprint**: The cleaned dataset spans 4,334 unique customers, 3,659 distinct products, and 18,402 invoices across 37 countries, generating £8,737,227.64 in gross revenue.
- **Geographic Concentration**: United Kingdom accounts for 89.19% of transactions versus 10.81% International, motivating explicit geographic fairness auditing.
- **Outlier Control**: Extreme wholesale quantities (>99.5th pct = 200 units, 1,705 rows) and unit prices (>£16.95, 793 rows) were winsorized for stable RFM feature scaling.

---

## 8. Artifact & File Inventory

### Figures (`reports/figures/`, 300 DPI PNG)
1. `/workspace/ecommerce-capstone/reports/figures/01_eda_monthly_trends.png`
2. `/workspace/ecommerce-capstone/reports/figures/02_eda_distributions.png`
3. `/workspace/ecommerce-capstone/reports/figures/03_feature_selection_and_pca.png`
4. `/workspace/ecommerce-capstone/reports/figures/04_tsne_customer_segments.png`
5. `/workspace/ecommerce-capstone/reports/figures/05_model_comparison_ranking.png`
6. `/workspace/ecommerce-capstone/reports/figures/06_roc_pr_curves.png`
7. `/workspace/ecommerce-capstone/reports/figures/07_shap_summary.png`
8. `/workspace/ecommerce-capstone/reports/figures/08_shap_waterfall_and_lime.png`
9. `/workspace/ecommerce-capstone/reports/figures/08b_lime_explanation.png`
10. `/workspace/ecommerce-capstone/reports/figures/09_pdp_ice_plots.png`
11. `/workspace/ecommerce-capstone/reports/figures/10_fairness_audit_mitigation.png`

### Executed Jupyter Notebooks (`notebooks/`)
- `/workspace/ecommerce-capstone/notebooks/01_eda_and_feature_engineering.ipynb`
- `/workspace/ecommerce-capstone/notebooks/02_modeling_and_evaluation.ipynb`
- `/workspace/ecommerce-capstone/notebooks/03_explainability_and_fairness.ipynb`

### Saved Models & JSON Artifacts (`models/`)
- `/workspace/ecommerce-capstone/models/best_model.joblib`
- `/workspace/ecommerce-capstone/models/serving_state.joblib`
- `/workspace/ecommerce-capstone/models/model_logistic_regression.joblib`
- `/workspace/ecommerce-capstone/models/model_decision_tree.joblib`
- `/workspace/ecommerce-capstone/models/model_random_forest.joblib`
- `/workspace/ecommerce-capstone/models/model_xgboost.joblib`
- `/workspace/ecommerce-capstone/models/model_lightgbm.joblib`
- `/workspace/ecommerce-capstone/models/metrics_summary.json`
- `/workspace/ecommerce-capstone/models/fairness_report.json`
- `/workspace/ecommerce-capstone/models/experiment_log.json`
- `/workspace/ecommerce-capstone/models/data_dictionary.json`
