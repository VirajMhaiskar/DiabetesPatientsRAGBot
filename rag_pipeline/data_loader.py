from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MISSING_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@dataclass
class DiabetesData:
    raw_df: pd.DataFrame
    clean_df: pd.DataFrame


def load_diabetes_data(csv_path: Path) -> DiabetesData:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    raw_df = raw_df.copy()
    raw_df["patient_id"] = raw_df.index.astype(int)

    clean_df = raw_df.copy()
    for column in MISSING_ZERO_COLUMNS:
        clean_df[column] = clean_df[column].replace(0, pd.NA)

    return DiabetesData(raw_df=raw_df, clean_df=clean_df)


def row_to_profile_text(row: pd.Series) -> str:
    outcome_label = "Diabetes-positive" if int(row["Outcome"]) == 1 else "Diabetes-negative"
    fields = [
        f"Patient ID: {int(row['patient_id'])}",
        f"Pregnancies: {row['Pregnancies']}",
        f"Glucose: {row['Glucose']}",
        f"Blood Pressure: {row['BloodPressure']}",
        f"Skin Thickness: {row['SkinThickness']}",
        f"Insulin: {row['Insulin']}",
        f"BMI: {row['BMI']}",
        f"Diabetes Pedigree Function: {row['DiabetesPedigreeFunction']}",
        f"Age: {row['Age']}",
        f"Outcome: {outcome_label}",
    ]
    return " | ".join(fields)

