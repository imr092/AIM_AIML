"""Comprehensive unit & integration tests for the eCommerce Capstone project."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.data_loader import PROJECT_ROOT, load_config
from src.evaluate import evaluate_classification, evaluate_ranking
from src.fairness import calibrate_group_thresholds, compute_group_fairness_metrics, popularity_debiased_scores
from src.genai_assistant import (
    explain_recommendation_nl,
    generate_data_dictionary_markdown,
    generate_eda_summary,
)
from src.preprocessing import clean_transactions


def test_clean_transactions_rules():
    raw = pd.DataFrame({
        "InvoiceNo": ["536365", "C536366", "536367", "536367", "536368", "536369", "536370"],
        "StockCode": ["85123A", "85123A", "POST", "22752", "22752", "22752", "22752"],
        "Description": ["LANTERN", "LANTERN", "POSTAGE", "BABUSHKA", "BABUSHKA", None, "BABUSHKA"],
        "Quantity": [6, -2, 1, 4, 4, 2, 0],
        "InvoiceDate": pd.to_datetime(["2011-01-01"] * 7),
        "UnitPrice": [2.55, 2.55, 18.0, 7.65, 7.65, 7.65, 7.65],
        "CustomerID": [17850.0, 17850.0, 17850.0, 17850.0, 17850.0, 17850.0, 17850.0],
        "Country": ["United Kingdom"] * 7,
    })
    cleaned, stats = clean_transactions(raw)
    assert len(cleaned) == 3  # 536365, 536367(22752), 536368(22752)
    assert stats["cancelled_rows"] == 1
    assert stats["non_product_code_rows"] == 1
    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["UnitPrice"] > 0).all()


def test_ranking_and_classification_metrics():
    cand = pd.DataFrame({
        "CustomerID": [1, 1, 1, 2, 2, 2],
        "StockCode": ["A", "B", "C", "A", "D", "E"],
    })
    scores = np.array([0.9, 0.5, 0.1, 0.8, 0.6, 0.2])
    gt = {1: {"A"}, 2: {"D"}}
    res = evaluate_ranking(cand, scores, gt, {"A", "B", "C", "D", "E"}, {"D", "E"}, k=2)
    assert res["hit_rate@2"] == 1.0
    assert res["recall@2"] == 1.0
    assert 0.5 < res["ndcg@2"] <= 1.0

    cls = evaluate_classification(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.8, 0.2]))
    assert cls["roc_auc"] == 1.0
    assert cls["pr_auc"] == 1.0


def test_fairness_calibration_and_debiasing():
    df = pd.DataFrame({
        "CustomerID": [1, 1, 2, 2, 3, 3, 4, 4],
        "grp": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "ui_popularity_score": [0.9, 0.1, 0.8, 0.2, 0.9, 0.1, 0.8, 0.2],
    })
    probs = np.array([0.9, 0.6, 0.8, 0.5, 0.4, 0.2, 0.3, 0.1])
    y_true = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    preds_cal, ths = calibrate_group_thresholds(df, probs, "grp", target_rate=0.5)
    assert set(ths.keys()) == {"A", "B"}
    per_u = {u: {"ndcg_at_k": 0.5, "recall_at_k": 0.5} for u in [1, 2, 3, 4]}
    fm = compute_group_fairness_metrics(df, "grp", y_true, preds_cal, per_u)
    assert fm["disparate_impact_ratio"] == 1.0

    debiased = popularity_debiased_scores(df, probs, alpha=0.5)
    # Long-tail item (pop=0.1) gets larger relative boost than head item (pop=0.9)
    assert (debiased[1] / probs[1]) > (debiased[0] / probs[0])


def test_genai_module_offline_fallback():
    with open(PROJECT_ROOT / "models" / "metrics_summary.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    with open(PROJECT_ROOT / "models" / "data_dictionary.json", "r", encoding="utf-8") as f:
        dd = json.load(f)

    eda_res = generate_eda_summary(m["cleaning_stats"])
    assert "summary" in eda_res and "541,909" in eda_res["summary"]
    md = generate_data_dictionary_markdown(dd)
    assert "| Variable | Role |" in md and "CustomerID" in md
    nl = explain_recommendation_nl(12415, "22629", "SPACEBOY LUNCH BOX", 0.584, [("Repeat", "5")])
    assert "12415" in nl and "22629" in nl


def test_fastapi_endpoints():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["n_known_users"] > 1000

    # Known user recommendation (standard + debiased)
    r_rec = client.get("/recommend/12415?top_k=5&debias=false")
    assert r_rec.status_code == 200
    rec_body = r_rec.json()
    assert len(rec_body["recommendations"]) == 5
    assert rec_body["cold_start_fallback"] is False

    r_deb = client.get("/recommend/12415?top_k=5&debias=true")
    assert r_deb.status_code == 200
    assert r_deb.json()["debias_applied"] is True

    # Cold-start unknown user fallback
    r_cold = client.get("/recommend/9999999?top_k=5")
    assert r_cold.status_code == 200
    assert r_cold.json()["cold_start_fallback"] is True

    # Explain endpoint using top recommended item
    top_sku = rec_body["recommendations"][0]["stock_code"]
    r_exp = client.post("/explain", json={"customer_id": 12415, "stock_code": top_sku})
    assert r_exp.status_code == 200
    exp_body = r_exp.json()
    assert "natural_language_explanation" in exp_body

    # Metrics endpoint
    r_met = client.get("/metrics")
    assert r_met.status_code == 200
    assert r_met.json()["best_model"] == body["best_model"]
