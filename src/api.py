"""Step 8: Local Production-Style FastAPI Recommendation & Explainability Service."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import joblib
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.data_loader import PROJECT_ROOT
from src.fairness import popularity_debiased_scores
from src.features import FEATURE_COLUMNS, generate_candidate_dataset
from src.genai_assistant import explain_recommendation_nl

app = FastAPI(
    title="eCommerce Product Recommendation API",
    description="Two-stage Hybrid ML Recommender with Popularity Debiasing & Explainability (Pillar 5 Capstone)",
    version="1.0.0",
)

_CACHE: Dict[str, Any] = {}


def _load_artifacts() -> Dict[str, Any]:
    if "model" not in _CACHE:
        models_dir = PROJECT_ROOT / "models"
        model_path = models_dir / "best_model.joblib"
        state_path = models_dir / "serving_state.joblib"
        metrics_path = models_dir / "metrics_summary.json"
        if not model_path.exists() or not state_path.exists():
            raise RuntimeError("Model artifacts not found. Run 'python -m src.pipeline' first.")
        _CACHE["model"] = joblib.load(model_path)
        _CACHE["serving"] = joblib.load(state_path)
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                _CACHE["metrics"] = json.load(f)
        else:
            _CACHE["metrics"] = {}
    return _CACHE


class ExplainRequest(BaseModel):
    customer_id: int
    stock_code: str


@app.get("/health")
def health() -> Dict[str, Any]:
    art = _load_artifacts()
    return {
        "status": "ok",
        "best_model": art["serving"]["best_model_name"],
        "n_known_users": int(len(art["serving"]["state"].user_ids)),
        "n_catalog_items": int(len(art["serving"]["state"].item_ids)),
    }


@app.get("/recommend/{customer_id}")
def recommend(
    customer_id: int,
    top_k: int = Query(default=10, ge=1, le=50),
    debias: bool = Query(default=False, description="Apply popularity-debiased re-ranking for long-tail fairness"),
) -> Dict[str, Any]:
    art = _load_artifacts()
    state = art["serving"]["state"]
    model = art["model"]

    if customer_id not in state.user_to_idx:
        top_idx = state.pop_rank_order[:top_k]
        recs = [
            {
                "rank": rank + 1,
                "stock_code": str(state.item_ids[idx]),
                "description": state.item_descriptions.get(str(state.item_ids[idx]), ""),
                "score": round(float(state.pop_scores[idx]), 4),
                "is_long_tail": str(state.item_ids[idx]) in state.long_tail_items,
            }
            for rank, idx in enumerate(top_idx)
        ]
        return {
            "customer_id": customer_id,
            "cold_start_fallback": True,
            "debias_applied": False,
            "model": "Popularity Fallback",
            "recommendations": recs,
        }

    cand_df = generate_candidate_dataset(state, [customer_id], target_df=None, pool_size=art["serving"]["pool_size"])
    X = cand_df[FEATURE_COLUMNS].fillna(0.0)
    probs = model.predict_proba(X)[:, 1]
    scores = popularity_debiased_scores(cand_df, probs, alpha=art["serving"]["debias_alpha"]) if debias else probs

    cand_df = cand_df.copy()
    cand_df["pred_prob"] = probs
    cand_df["final_score"] = scores
    top_df = cand_df.sort_values("final_score", ascending=False).head(top_k)

    recs: List[Dict[str, Any]] = []
    for rank, row in enumerate(top_df.itertuples(index=False), start=1):
        sc = str(row.StockCode)
        recs.append({
            "rank": rank,
            "stock_code": sc,
            "description": state.item_descriptions.get(sc, ""),
            "predicted_probability": round(float(row.pred_prob), 4),
            "final_score": round(float(row.final_score), 4),
            "is_long_tail": sc in state.long_tail_items,
            "prev_bought_count": int(row.ui_prev_bought_count),
        })

    return {
        "customer_id": customer_id,
        "cold_start_fallback": False,
        "debias_applied": debias,
        "model": art["serving"]["best_model_name"],
        "recommendations": recs,
    }


@app.post("/explain")
def explain(req: ExplainRequest) -> Dict[str, Any]:
    art = _load_artifacts()
    state = art["serving"]["state"]
    model = art["model"]

    if req.customer_id not in state.user_to_idx:
        raise HTTPException(status_code=404, detail=f"CustomerID {req.customer_id} not found in historical training window.")
    if req.stock_code not in state.item_to_idx:
        raise HTTPException(status_code=404, detail=f"StockCode {req.stock_code} not found in catalog.")

    cand_df = generate_candidate_dataset(state, [req.customer_id], target_df=None, pool_size=art["serving"]["pool_size"])
    match = cand_df[cand_df["StockCode"] == req.stock_code]
    if match.empty:
        raise HTTPException(
            status_code=404,
            detail=f"StockCode {req.stock_code} is outside Customer {req.customer_id}'s Stage-1 candidate pool.",
        )

    X_row = match[FEATURE_COLUMNS].fillna(0.0)
    prob = float(model.predict_proba(X_row)[:, 1][0])
    row_dict = X_row.iloc[0].to_dict()

    drivers = [
        ("Historical repeat purchases", f"{int(row_dict['ui_prev_bought_count'])} prior order(s)"),
        ("Item-KNN collaborative affinity", f"{row_dict['ui_item_knn_score']:.3f}"),
        ("TruncatedSVD latent match", f"{row_dict['ui_svd_score']:.3f}"),
        ("TF-IDF content similarity", f"{row_dict['ui_content_tfidf_score']:.3f}"),
        ("Item popularity percentile", f"{row_dict['item_popularity_rank_pct']*100:.1f}%"),
    ]
    desc = state.item_descriptions.get(req.stock_code, req.stock_code)
    nl_text = explain_recommendation_nl(
        customer_id=req.customer_id,
        stock_code=req.stock_code,
        item_description=desc,
        predicted_prob=prob,
        top_drivers=drivers,
    )

    return {
        "customer_id": req.customer_id,
        "stock_code": req.stock_code,
        "description": desc,
        "predicted_probability": round(prob, 4),
        "key_signals": {k: v for k, v in drivers},
        "natural_language_explanation": nl_text,
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    art = _load_artifacts()
    m = art.get("metrics", {})
    return {
        "best_model": m.get("best_model_name"),
        "ranking_summary": m.get("ranking_summary", {}),
        "classification_summary": m.get("classification_summary", {}),
        "runtime_seconds": m.get("runtime_seconds"),
    }
