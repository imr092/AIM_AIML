"""Model training, evaluation, overfitting audit, and artifact persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.evaluate import evaluate_classification, evaluate_ranking
from src.features import FEATURE_COLUMNS, HistoricalRecommenderState


def build_supervised_models(random_seed: int = 42) -> Dict[str, Any]:
    """Instantiate diverse supervised re-ranking models with regularized configs."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=random_seed)),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=60, random_state=random_seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=30,
            random_state=random_seed, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            eval_metric="logloss", random_state=random_seed, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250, num_leaves=31, max_depth=7, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=random_seed, n_jobs=-1, verbose=-1,
        ),
    }


def train_and_evaluate_all_models(
    train_cand_df: pd.DataFrame,
    test_cand_df: pd.DataFrame,
    test_ground_truth: Dict[int, set],
    test_state: HistoricalRecommenderState,
    models_dir: Path,
    k: int = 10,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 4 unsupervised retrieval baselines + 5 supervised hybrid re-rankers on identical test users."""
    models_dir.mkdir(parents=True, exist_ok=True)
    all_catalog = set(test_state.item_ids.tolist())
    long_tail = test_state.long_tail_items

    ranking_summary: Dict[str, Dict[str, Any]] = {}
    classification_summary: Dict[str, Dict[str, Any]] = {}
    overfitting_audit: Dict[str, Dict[str, float]] = {}
    test_scores_map: Dict[str, np.ndarray] = {}
    supervised_probs: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, Any] = {}

    # 1. Unsupervised / Retrieval Baselines
    baselines = {
        "Popularity Baseline": "ui_popularity_score",
        "Content-Based (TF-IDF)": "ui_content_tfidf_score",
        "Item-KNN CF": "ui_item_knn_score",
        "TruncatedSVD MF": "ui_svd_score",
    }
    for name, col in baselines.items():
        scores = test_cand_df[col].to_numpy(dtype=np.float64)
        res = evaluate_ranking(test_cand_df, scores, test_ground_truth, all_catalog, long_tail, k=k)
        ranking_summary[name] = {kk: vv for kk, vv in res.items() if kk != "per_user"}
        test_scores_map[name] = scores

    # 2. Supervised Hybrid Re-Rankers
    X_train = train_cand_df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = train_cand_df["y"].to_numpy(dtype=np.int32)
    X_test = test_cand_df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y_test = test_cand_df["y"].to_numpy(dtype=np.int32)

    sup_models = build_supervised_models(random_seed=random_seed)
    for name, model in sup_models.items():
        model.fit(X_train, y_train)
        train_prob = model.predict_proba(X_train)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

        train_cls = evaluate_classification(y_train, train_prob)
        test_cls = evaluate_classification(y_test, test_prob)
        rk = evaluate_ranking(test_cand_df, test_prob, test_ground_truth, all_catalog, long_tail, k=k)

        ranking_summary[name] = {kk: vv for kk, vv in rk.items() if kk != "per_user"}
        classification_summary[name] = test_cls
        overfitting_audit[name] = {
            "train_roc_auc": train_cls["roc_auc"],
            "test_roc_auc": test_cls["roc_auc"],
            "auc_gap": round(train_cls["roc_auc"] - test_cls["roc_auc"], 4),
            "train_log_loss": train_cls["log_loss"],
            "test_log_loss": test_cls["log_loss"],
        }
        test_scores_map[name] = test_prob
        supervised_probs[name] = test_prob
        trained_models[name] = model

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, models_dir / f"model_{safe_name}.joblib")

    # Select best model by NDCG@K (tie-break by ROC-AUC)
    best_model_name = max(
        supervised_probs.keys(),
        key=lambda m: (ranking_summary[m][f"ndcg@{k}"], classification_summary[m]["roc_auc"]),
    )
    joblib.dump(trained_models[best_model_name], models_dir / "best_model.joblib")

    return {
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "trained_models": trained_models,
        "ranking_summary": ranking_summary,
        "classification_summary": classification_summary,
        "overfitting_audit": overfitting_audit,
        "supervised_probs": supervised_probs,
        "test_scores_map": test_scores_map,
    }
