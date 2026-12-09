"""Research tools: deterministic queries over synthetic sample datasets with citations."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from utils.config import SAMPLE_DATA_DIR


def _load_benchmarks() -> list[dict[str, Any]]:
    path = SAMPLE_DATA_DIR / "benchmarks.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _load_vendor_pricing() -> pd.DataFrame:
    path = SAMPLE_DATA_DIR / "vendor_pricing.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def list_available_datasets() -> dict[str, Any]:
    """List available synthetic datasets, categories, and topic IDs for grounded research."""
    benchmarks = _load_benchmarks()
    vendors = _load_vendor_pricing()
    return {
        "status": "ok",
        "datasets": [
            {
                "name": "benchmarks.json",
                "topic_ids": [item.get("topic_id") for item in benchmarks],
                "categories": sorted({str(item.get("category", "")) for item in benchmarks}),
            },
            {
                "name": "vendor_pricing.csv",
                "vendors": vendors["vendor"].tolist() if not vendors.empty else [],
                "categories": sorted(vendors["category"].unique().tolist()) if not vendors.empty else [],
            },
        ],
    }


def search_knowledge_base(query: str, category: str = "all") -> dict[str, Any]:
    """Search synthetic benchmark and vendor pricing datasets and return cited matches.

    Args:
        query: Search keywords describing the topic, metric, or vendor to look up.
        category: Optional category filter (e.g. 'market_research', 'go_to_market',
            'infrastructure', 'operations', or 'all').
    """
    tokens = [tok for tok in re.split(r"\W+", query.lower()) if len(tok) > 2]
    norm_category = (category or "all").strip().lower()

    benchmark_matches: list[dict[str, Any]] = []
    for item in _load_benchmarks():
        item_cat = str(item.get("category", "")).lower()
        if norm_category not in ("", "all") and item_cat != norm_category:
            continue
        blob = json.dumps(item).lower()
        score = sum(1 for tok in tokens if tok in blob) if tokens else 1
        if score > 0:
            benchmark_matches.append({"relevance_score": score, **item})

    benchmark_matches.sort(key=lambda x: x["relevance_score"], reverse=True)

    vendors_df = _load_vendor_pricing()
    vendor_matches: list[dict[str, Any]] = []
    if not vendors_df.empty:
        for idx, row in vendors_df.iterrows():
            row_dict = row.to_dict()
            row_cat = str(row_dict.get("category", "")).lower()
            if norm_category not in ("", "all") and row_cat != norm_category:
                continue
            blob = " ".join(str(v) for v in row_dict.values()).lower()
            score = sum(1 for tok in tokens if tok in blob) if tokens else 1
            if score > 0:
                vendor_matches.append(
                    {
                        "relevance_score": score,
                        "source": f"sample_data/vendor_pricing.csv#row_{idx + 2}",
                        **row_dict,
                    }
                )
        vendor_matches.sort(key=lambda x: x["relevance_score"], reverse=True)

    fallback_used = False
    if not benchmark_matches and not vendor_matches:
        fallback_used = True
        benchmark_matches = _load_benchmarks()[:2]

    return {
        "status": "ok",
        "query": query,
        "category": category,
        "fallback_to_general_benchmarks": fallback_used,
        "benchmark_matches": benchmark_matches[:4],
        "vendor_matches": vendor_matches[:5],
        "citation_note": "All metrics originate strictly from local synthetic datasets in sample_data/.",
    }


def get_benchmark_record(topic_id: str) -> dict[str, Any]:
    """Fetch a specific benchmark record by exact topic_id with source citation."""
    target = topic_id.strip().lower()
    for item in _load_benchmarks():
        if str(item.get("topic_id", "")).lower() == target:
            return {"status": "ok", "record": item}
    return {
        "status": "not_found",
        "topic_id": topic_id,
        "available_topic_ids": [item.get("topic_id") for item in _load_benchmarks()],
    }
