from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from rag_pipeline.analytics import (
    analytics_text,
    build_analytics_snapshot,
    detect_intent,
    detect_patient_id,
)
from rag_pipeline.llm import GeminiClient
from rag_pipeline.retriever import PatientRetriever


@dataclass
class ChatResult:
    answer: str
    intent: str
    context: str


class DiabetesChatEngine:
    def __init__(self, retriever: PatientRetriever, llm: GeminiClient, clean_df: pd.DataFrame) -> None:
        self.retriever = retriever
        self.llm = llm
        self.clean_df = clean_df

    def ask(self, query: str, top_k: int = 5) -> ChatResult:
        intent = detect_intent(query)
        patient_id = detect_patient_id(query)

        context_parts: list[str] = []
        if intent in {"aggregate_analytics", "hybrid"}:
            snapshot = build_analytics_snapshot(self.clean_df)
            context_parts.append("Dataset analytics summary:\n" + analytics_text(snapshot))

        if patient_id is not None:
            patient_doc = self.retriever.fetch_by_patient_id(patient_id)
            if patient_doc:
                context_parts.append("Direct patient lookup result:\n" + patient_doc["text"])
            else:
                context_parts.append(f"No patient found for patient_id={patient_id}.")
        else:
            retrieved = self.retriever.retrieve(query, top_k=top_k)
            retrieved_text = "\n".join(
                [f"- (score={item['score']:.3f}) {item['text']}" for item in retrieved]
            )
            context_parts.append(f"Top {top_k} retrieved patient records:\n{retrieved_text}")

        combined_context = "\n\n".join(context_parts)

        prompt = f"""
You are a diabetes dataset assistant.
Use ONLY the provided context from the dataset to answer.
If information is unavailable in context, say so clearly.
Do not provide diagnosis or treatment advice.
Give concise, clear, data-grounded answers.

User question:
{query}

Context:
{combined_context}
"""
        answer = self.llm.generate_answer(prompt.strip())
        return ChatResult(answer=answer, intent=intent, context=combined_context)

