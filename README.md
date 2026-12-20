# eCommerce Product Recommendation System (ML Capstone Project)

**Author:** MINGFENG SHAN
**Program:** Post Graduate Diploma in Artificial Intelligence and Machine Learning - December 2025
**Repository:** https://github.com/imr092/AIM_AIML

## Final Deliverables

| Deliverable | File |
|---|---|
| Final Report (Word) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Report.docx](reports/MINGFENG_SHAN_Pillar5_Capstone_Report.docx) |
| Final Report (PDF) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Report.pdf](reports/MINGFENG_SHAN_Pillar5_Capstone_Report.pdf) |
| Technical Deck (PowerPoint) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Technical_Deck.pptx](reports/MINGFENG_SHAN_Pillar5_Capstone_Technical_Deck.pptx) |
| Technical Deck (PDF) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Technical_Deck.pdf](reports/MINGFENG_SHAN_Pillar5_Capstone_Technical_Deck.pdf) |
| Business Deck (PowerPoint) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Business_Deck.pptx](reports/MINGFENG_SHAN_Pillar5_Capstone_Business_Deck.pptx) |
| Business Deck (PDF) | [reports/MINGFENG_SHAN_Pillar5_Capstone_Business_Deck.pdf](reports/MINGFENG_SHAN_Pillar5_Capstone_Business_Deck.pdf) |
| Quantitative Results Summary | [reports/RESULTS_SUMMARY.md](reports/RESULTS_SUMMARY.md) |

[![CI](https://img.shields.io/badge/tests-5%2F5%20passing-brightgreen)](#testing--ci)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](#quick-start)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](#step-8-local-api-deployment--mlops)

End-to-end, 100% reproducible **Two-Stage Hybrid eCommerce Product Recommendation System** built on the real **UCI Online Retail** dataset (`541,909` raw transactions → `391,150` cleaned transactions across `4,334` customers, `3,659` SKUs, and `37` countries, totalling `£8.74M` in gross revenue).

## Key Highlights

- **Zero-Leakage Rolling Temporal Evaluation**: Strict temporal feature cutoffs (`< 2011-09-01` for training features, `< 2011-11-01` for test features) evaluated on **1,540 held-out future test users** (`154,000` candidate pairs).
- **9-Model Benchmark**: Compares 4 retrieval baselines (`Popularity`, `Content-Based TF-IDF`, `Item-KNN CF`, `TruncatedSVD MF`) against 5 hybrid supervised re-rankers (`Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`).
- **Winning Model — LightGBM**: Achieves **NDCG@10 = 0.3588** (+290% over Popularity Baseline, +32.4% over TruncatedSVD), **Hit Rate@10 = 82.73%**, **ROC-AUC = 0.8260**, and **PR-AUC = 0.3845**.
- **Explainable AI (XAI)**: Global & local **SHAP** (beeswarm + waterfall), **LIME** local surrogate explanations, and **PDP + ICE** plots.
- **Ethical AI & Fairness Auditing**: Quantifies disparities across **Geographic Market (UK vs. International)**, **Spending Tier**, **User Tenure**, and **Item Popularity (Head vs. Long-Tail)**, and implements two real post-processing mitigations (**Group-Aware Threshold Calibration** and **Popularity-Debiased Re-Ranking**).
- **Production-Ready MLOps (Step 8) & GenAI Assistant (Step 9)**: FastAPI serving layer, Dockerfile, GitHub Actions CI, `pytest` test suite, and LLM-ready GenAI explanation & EDA summary module.

---

## Repository Structure

```text
ecommerce-capstone/
├── configs/config.yaml              # Centralized parameters & random seeds
├── data/
│   ├── raw/                         # Raw UCI Online Retail data (auto-downloaded)
│   ├── processed/                   # Cleaned transactions
│   └── data_dictionary.md           # Data dictionary (variables, types, units, notes)
├── src/
│   ├── data_loader.py               # Download, load & Data Dictionary generation
│   ├── preprocessing.py             # Cleaning, winsorization, temporal split & EDA plots
│   ├── features.py                  # 25 leak-free RFM, item, KNN, SVD & TF-IDF features
│   ├── feature_selection.py         # Mutual Info, RF/L1 selection, PCA & t-SNE
│   ├── models.py                    # 9 models + overfitting audit + joblib persistence
│   ├── evaluate.py                  # Ranking & classification metrics + plots
│   ├── explainability.py            # SHAP, LIME, PDP & ICE visualisations
│   ├── fairness.py                  # 4-dimension bias audit + 2 real mitigations
│   ├── pipeline.py                  # End-to-end config-driven runner
│   ├── api.py                       # Step 8: FastAPI serving & explainability endpoints
│   └── genai_assistant.py           # Step 9: OpenAI-compatible GenAI assistant
├── models/                          # Saved .joblib models & JSON audit reports
├── notebooks/                       # 3 executed Jupyter notebooks with embedded outputs
├── reports/
│   ├── MINGFENG_SHAN_Pillar5_Capstone_Report.docx / .pdf          # Final written report
│   ├── MINGFENG_SHAN_Pillar5_Capstone_Technical_Deck.pptx / .pdf  # Technical presentation
│   ├── MINGFENG_SHAN_Pillar5_Capstone_Business_Deck.pptx / .pdf   # Business presentation
│   ├── RESULTS_SUMMARY.md           # Full verified quantitative results
│   └── figures/                     # 11 publication-grade 300 DPI PNG figures
├── tests/test_capstone.py           # Unit & FastAPI integration tests
├── Dockerfile                       # Containerized API deployment
├── requirements.txt                 # Reproducible Python dependencies
└── .github/workflows/ci.yml         # Automated CI workflow
```

---

## Model Benchmark Results (Held-Out Test: Nov–Dec 2011, n = 1,540 Users)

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

---

## Bias & Fairness Audit Summary

| Audit Dimension | Mitigation Applied | DPD Before | DPD After | DIR Before | DIR After | EOD Before | EOD After |
|---|---|---:|---:|---:|---:|---:|---:|
| Geographic Market (UK vs. Intl) | Group Threshold Calibration | 0.0276 | 0.0000 | 0.7790 | 1.0000 | 0.0496 | 0.0168 |
| Spending Tier (Low / Mid / High) | Group Threshold Calibration | 0.1425 | 0.0000 | 0.1021 | 1.0000 | 0.3949 | 0.0303 |
| User Tenure (New vs. Repeat) | Group Threshold Calibration | 0.0999 | 0.0000 | 0.1744 | 1.0000 | 0.3414 | 0.0476 |
| Item Popularity (Head vs. Long-Tail) | Popularity Debiasing (alpha=0.35) | 0.0796 | 0.0689 | 0.3288 | 0.4065 | 0.2009 | 0.1630 |

Popularity-debiased re-ranking (`alpha = 0.35`) increases **Long-Tail Exposure@10 from 12.54% to 15.16% (+20.9% relative)** and **Catalog Coverage@10 from 41.11% to 44.14%** with only a **-0.0040 (-1.1%)** change in NDCG@10.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full end-to-end pipeline (downloads dataset if needed, trains all 9 models, generates all 11 charts)
python -m src.pipeline

# 2. Run automated test suite
pytest -v tests/
```

## Step 8: Local API Deployment & MLOps

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Available endpoints:
- `GET /health` — service status & catalog metadata
- `GET /recommend/{customer_id}?top_k=10&debias=false` — personalized Top-K recommendations (with optional popularity debiasing and cold-start fallback)
- `POST /explain` — JSON body `{"customer_id": 12415, "stock_code": "22629"}` returning signal drivers & natural-language explanation
- `GET /metrics` — benchmark model performance summary

Docker deployment:
```bash
docker build -t ecommerce-recommender .
docker run -p 8000:8000 ecommerce-recommender
```

## Step 9: Generative AI Integration

`src/genai_assistant.py` provides LLM-powered automated EDA summaries, Markdown data dictionary generation, and natural-language recommendation explanations via any OpenAI-compatible endpoint (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`), with deterministic data-grounded fallback templates for offline reproducibility.

## Dataset Citation

> Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. Journal of Database Marketing & Customer Strategy Management, 19(3), 197-208.  
> Source: https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx

## Data & Large Artifacts

All files under `data/` and `models/` are tracked in this repository except `models/serving_state.joblib` (≈75 MB), which exceeds GitHub's 50 MB file-size warning threshold and is excluded via `.gitignore`. It is regenerated automatically by the end-to-end pipeline:

```bash
# Downloads the raw UCI Online Retail dataset if missing, rebuilds cleaned data,
# retrains all models, and regenerates models/serving_state.joblib (required by src/api.py)
python -m src.pipeline
```

The raw dataset can also be downloaded directly from UCI:

```bash
mkdir -p data/raw
curl -L -o data/raw/Online_Retail.xlsx "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
```
