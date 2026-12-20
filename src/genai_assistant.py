"""Step 9 (Optional Bonus): Generative AI Assistant for EDA Summaries, Data Dictionaries & NL Explanations.

Supports any OpenAI-compatible Chat Completions endpoint via environment variables:
  - OPENAI_API_KEY
  - OPENAI_BASE_URL (default: https://api.openai.com/v1)
  - OPENAI_MODEL (default: gpt-4o-mini)

When no API key is configured, falls back cleanly to deterministic, data-grounded templates
so all code, notebooks, API endpoints, and CI tests execute 100% reproducibly offline.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Tuple


def _call_llm(system_prompt: str, user_prompt: str, timeout: int = 15) -> str | None:
    """Optional OpenAI-compatible chat completion call; returns None if unconfigured or unreachable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    payload = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def generate_eda_summary(cleaning_stats: Dict[str, Any]) -> Dict[str, str]:
    """Auto-generate an executive EDA narrative strictly grounded in computed cleaning statistics."""
    prompt = f"Summarize these verified UCI Online Retail cleaning & EDA metrics in 4 concise bullet points:\n{json.dumps(cleaning_stats, indent=2)}"
    llm_out = _call_llm(
        "You are a senior data scientist. Only cite exact numbers from the provided JSON.",
        prompt,
    )
    if llm_out:
        return {"mode": "llm", "summary": llm_out}

    fallback = (
        f"- **Dataset Scale & Retention**: Starting from {cleaning_stats['raw_rows']:,} raw transaction lines "
        f"({cleaning_stats['date_min'][:10]} to {cleaning_stats['date_max'][:10]}), data hygiene removed "
        f"{cleaning_stats['missing_customer_id']:,} guest rows without CustomerID, {cleaning_stats['cancelled_rows']:,} "
        f"cancellations, {cleaning_stats['non_product_code_rows']:,} non-SKU fee lines, and "
        f"{cleaning_stats['duplicates_removed_after_filter']:,} duplicates, retaining {cleaning_stats['cleaned_rows']:,} "
        f"valid transactions ({cleaning_stats['retention_rate_pct']}%).\n"
        f"- **Catalog & Customer Footprint**: The cleaned dataset spans {cleaning_stats['unique_customers']:,} unique customers, "
        f"{cleaning_stats['unique_items']:,} distinct products, and {cleaning_stats['unique_invoices']:,} invoices across "
        f"{cleaning_stats['unique_countries']} countries, generating £{cleaning_stats['total_revenue_gbp']:,.2f} in gross revenue.\n"
        f"- **Geographic Concentration**: United Kingdom accounts for {cleaning_stats['uk_transaction_share_pct']}% of transactions "
        f"versus {round(100.0 - cleaning_stats['uk_transaction_share_pct'], 2)}% International, motivating explicit geographic fairness auditing.\n"
        f"- **Outlier Control**: Extreme wholesale quantities (>99.5th pct = {cleaning_stats['quantity_cap_995']:.0f} units, "
        f"{cleaning_stats['quantity_outliers_capped']:,} rows) and unit prices (>£{cleaning_stats['unit_price_cap_995']:.2f}, "
        f"{cleaning_stats['unit_price_outliers_capped']:,} rows) were winsorized for stable RFM feature scaling."
    )
    return {"mode": "deterministic_fallback", "summary": fallback}


def generate_data_dictionary_markdown(data_dict: List[Dict[str, Any]]) -> str:
    """Format structured data dictionary entries into a clean Markdown table."""
    lines = [
        "| Variable | Role | Type | Unit | Raw Missing | Allowed Values / Notes |",
        "|---|---|---|---|---:|---|",
    ]
    bt = chr(96)
    for e in data_dict:
        lines.append(
            f"| {bt}{e['variable']}{bt} | {e['role']} | {e['type']} | {e['unit']} | {e['raw_missing']:,} | {e['allowed_values']} |"
        )
    return "\n".join(lines)


def explain_recommendation_nl(
    customer_id: int,
    stock_code: str,
    item_description: str,
    predicted_prob: float,
    top_drivers: List[Tuple[str, str]],
) -> str:
    """Generate a natural-language recommendation explanation for end-users or merchandisers."""
    driver_str = "; ".join([f"{k}: {v}" for k, v in top_drivers])
    llm_out = _call_llm(
        "Write a concise, helpful 2-sentence eCommerce recommendation explanation using only the supplied signals.",
        f"Customer {customer_id}, Item {stock_code} ({item_description}), Score={predicted_prob:.3f}, Signals: {driver_str}",
    )
    if llm_out:
        return llm_out

    return (
        f"Recommended '{item_description}' (SKU {stock_code}) for Customer {customer_id} "
        f"with an estimated next-window purchase probability of {predicted_prob * 100:.1f}%. "
        f"Key model drivers: {driver_str}."
    )
