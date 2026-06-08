from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag_pipeline.chat_engine import DiabetesChatEngine
from rag_pipeline.config import AppConfig
from rag_pipeline.data_loader import load_diabetes_data
from rag_pipeline.llm import GeminiClient
from rag_pipeline.retriever import PatientRetriever


@st.cache_resource(show_spinner=False)
def build_engine(project_root: Path) -> DiabetesChatEngine:
    config = AppConfig.from_project_root(project_root)
    data = load_diabetes_data(config.data_path)

    retriever = PatientRetriever(index_dir=config.index_dir, embedding_model=config.embedding_model)
    retriever.build_or_load_index(data.raw_df)

    llm = GeminiClient(api_key=config.gemini_api_key, model_name=config.gemini_model)
    return DiabetesChatEngine(retriever=retriever, llm=llm, clean_df=data.clean_df)


def main() -> None:
    st.set_page_config(page_title="Diabetes RAG Chatbot", page_icon=":stethoscope:", layout="wide")
    st.title("Diabetes RAG Chatbot")
    st.caption("Answers are grounded on your uploaded diabetes dataset.")
    st.warning(
        "This tool is for informational use only and is not medical advice, diagnosis, or treatment."
    )

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K retrieved records", min_value=1, max_value=15, value=5)
        show_context = st.checkbox("Show retrieval context", value=True)

    project_root = Path(__file__).resolve().parent
    engine = build_engine(project_root)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("context") and show_context and msg["role"] == "assistant":
                with st.expander("Retrieved Context"):
                    st.text(msg["context"])

    user_query = st.chat_input("Ask about patient records, risk factors, or dataset statistics...")
    if not user_query:
        return

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = engine.ask(user_query, top_k=top_k)
        st.markdown(result.answer)
        if show_context:
            with st.expander("Retrieved Context"):
                st.text(result.context)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "context": result.context,
        }
    )


if __name__ == "__main__":
    main()

