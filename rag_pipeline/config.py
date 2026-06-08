from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path
    data_path: Path
    index_dir: Path
    gemini_api_key: str | None
    gemini_model: str
    embedding_model: str

    @staticmethod
    def from_project_root(project_root: Path) -> "AppConfig":
        # Force-load .env from project root so Streamlit launch location does not matter.
        load_dotenv(project_root / ".env", override=False)
        return AppConfig(
            base_dir=project_root,
            data_path=project_root / "diabetes.csv",
            index_dir=project_root / ".rag_index",
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            embedding_model="all-MiniLM-L6-v2",
        )

