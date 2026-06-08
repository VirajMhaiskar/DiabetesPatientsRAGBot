# Diabetes RAG Chatbot (Streamlit + Gemini)

This project builds a Retrieval-Augmented Generation (RAG) chatbot over the `diabetes.csv` dataset.

It supports:
- General dataset Q&A (counts, averages, prevalence, comparisons)
- Patient-specific lookups (for example: `patient 53`)
- Hybrid answers using retrieval context + analytics summary

## 1) Setup in a virtual environment (Windows PowerShell)

```powershell
cd "C:\Users\viraj\OneDrive\Desktop\New Project"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Configure Gemini API

```powershell
copy .env.example .env
```

Then edit `.env` and set:
- `GEMINI_API_KEY`
- Optional: `GEMINI_MODEL` (default is `gemini-1.5-flash`)

## 3) Run the app

```powershell
streamlit run streamlit_app.py
```

## Example questions

- `How many patients are diabetes positive?`
- `What is the average BMI and glucose in the dataset?`
- `Show patient 120 and explain risk factors from this row.`
- `Compare likely risk characteristics between outcome 1 and 0 based on retrieved examples.`

## Notes

- Answers are grounded in your local dataset context.
- This tool is informational only and does not provide medical diagnosis/treatment advice.

