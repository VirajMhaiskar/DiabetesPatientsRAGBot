from __future__ import annotations

import re
from typing import Any

import pandas as pd


def detect_patient_id(query: str) -> int | None:
    patterns = [
        r"patient\s*id\s*(\d+)",
        r"patient\s*(\d+)",
        r"row\s*(\d+)",
        r"id\s*(\d+)",
    ]
    q = query.lower()
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            return int(match.group(1))
    return None


def detect_intent(query: str) -> str:
    q = query.lower()
    analytic_keywords = [
        "average",
        "mean",
        "median",
        "distribution",
        "how many",
        "count",
        "percentage",
        "compare",
        "trend",
        "highest",
        "lowest",
        "max",
        "min",
    ]
    if detect_patient_id(q) is not None:
        return "patient_specific"
    if any(k in q for k in analytic_keywords):
        return "aggregate_analytics"
    return "hybrid"


def build_analytics_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    total = len(df)
    positives = int(df["Outcome"].sum())
    negative = total - positives
    prevalence = (positives / total) * 100 if total else 0.0
    return {
        "total_patients": total,
        "positive_cases": positives,
        "negative_cases": negative,
        "prevalence_percent": round(prevalence, 2),
        "avg_age": round(float(df["Age"].mean()), 2),
        "avg_bmi": round(float(df["BMI"].dropna().mean()), 2),
        "avg_glucose": round(float(df["Glucose"].dropna().mean()), 2),
    }


def analytics_text(snapshot: dict[str, Any]) -> str:
    return (
        f"Total patients: {snapshot['total_patients']}, "
        f"Diabetes-positive: {snapshot['positive_cases']}, "
        f"Diabetes-negative: {snapshot['negative_cases']}, "
        f"Prevalence: {snapshot['prevalence_percent']}%, "
        f"Average age: {snapshot['avg_age']}, "
        f"Average BMI: {snapshot['avg_bmi']}, "
        f"Average glucose: {snapshot['avg_glucose']}."
    )

