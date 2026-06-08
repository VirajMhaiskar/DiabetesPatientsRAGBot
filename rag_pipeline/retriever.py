from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from rag_pipeline.data_loader import row_to_profile_text


class PatientRetriever:
    def __init__(self, index_dir: Path, embedding_model: str) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self.model = SentenceTransformer(self.embedding_model_name)
        self.embeddings: np.ndarray | None = None
        self.documents: list[dict[str, Any]] = []

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    @property
    def docs_path(self) -> Path:
        return self.index_dir / "documents.json"

    def build_or_load_index(self, raw_df: pd.DataFrame) -> None:
        if self.embeddings_path.exists() and self.docs_path.exists():
            self.embeddings = np.load(self.embeddings_path)
            self.documents = json.loads(self.docs_path.read_text(encoding="utf-8"))
            return

        docs: list[dict[str, Any]] = []
        texts: list[str] = []
        for _, row in raw_df.iterrows():
            text = row_to_profile_text(row)
            docs.append(
                {
                    "patient_id": int(row["patient_id"]),
                    "text": text,
                    "outcome": int(row["Outcome"]),
                }
            )
            texts.append(text)

        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        np.save(self.embeddings_path, embeddings)
        self.docs_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")

        self.embeddings = embeddings
        self.documents = docs

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self.embeddings is None or not self.documents:
            raise RuntimeError("Index not initialized. Call build_or_load_index() first.")

        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            doc = self.documents[int(idx)]
            results.append(
                {
                    "patient_id": doc["patient_id"],
                    "text": doc["text"],
                    "score": float(scores[int(idx)]),
                    "outcome": doc["outcome"],
                }
            )
        return results

    def fetch_by_patient_id(self, patient_id: int) -> dict[str, Any] | None:
        for doc in self.documents:
            if int(doc["patient_id"]) == int(patient_id):
                return doc
        return None

