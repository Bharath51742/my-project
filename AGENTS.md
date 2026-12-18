# DOCUMIND Development Guide

## Commands

- Install dependencies: `python -m pip install -r requirements.txt`
- Run Streamlit: `streamlit run app.py`
- Run API: `uvicorn api:app --reload`
- Run tests: `pytest -q`

## Architecture

Keep document processing and database operations in `backend.py` and `db.py`. Keep Gemini
calls in `ai.py`. Do not put duplicate PDF or retrieval logic in `app.py` or `api.py`.

## Database

The three core tables are `documents`, `document_chunks`, and `chat_history`. `chat_sources`
stores optional source references for history entries.
