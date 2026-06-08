from __future__ import annotations

from google import genai


class GeminiClient:
    def __init__(self, api_key: str | None, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name

    def generate_answer(self, prompt: str) -> str:
        if not self.api_key:
            return (
                "Gemini API key is not configured. Please set GEMINI_API_KEY in your "
                ".env file, then restart Streamlit."
            )

        try:
            client = genai.Client(api_key=self.api_key)
            model_candidates = [
                self.model_name,
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
                "gemini-1.5-flash-latest",
            ]
            last_error: Exception | None = None

            for model_name in model_candidates:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    text = getattr(response, "text", None)
                    if text:
                        return text.strip()
                    return "The model returned an empty response. Please try rephrasing your question."
                except Exception as model_exc:  # pragma: no cover - runtime/network dependent
                    last_error = model_exc
                    continue

            return (
                "Gemini request failed for all fallback models. "
                f"Last error: {last_error}"
            )
        except Exception as exc:  # pragma: no cover - network/SDK runtime guard
            return f"Gemini request failed: {exc}"

