# DOCUMIND – Chat With Your PDFs

## 1. Project Introduction

DOCUMIND is an AI-powered PDF document question-answering MVP built with Streamlit, FastAPI, SQLite, PyPDF, and the Google Gemini API. It retrieves relevant sections from uploaded PDFs via Retrieval-Augmented Generation (RAG) and generates grounded answers strictly from uploaded document content with page citations.

## 2. Project Objectives

- Enable uploading and indexing of one or multiple PDF documents with duplicate prevention.
- Extract page-aware text, split it into overlapping chunks, and persist metadata and chunks in SQLite.
- Retrieve relevant context using Gemini semantic embeddings with automatic keyword-matching fallback.
- Generate grounded answers strictly from retrieved chunks and refuse unsupported or prompt-injection queries.
- Display document filenames and page references alongside answers.
- Persist conversation history and make it viewable on a dedicated History screen and via REST API.
- Generate and export personalized daily study plans from syllabus PDFs.

## 3. Features

- Multi-PDF upload, validation (`.pdf`, non-empty, non-corrupted, unlocked), and SHA-256 duplicate detection
- Page-aware PyPDF extraction and configurable overlapping chunking
- Persistent SQLite storage (`documents`, `document_chunks`, `chunk_embeddings`, `chat_history`, `chat_sources`)
- Hybrid RAG retrieval (Gemini embeddings + cosine similarity with stopword-filtered keyword fallback)
- Grounded Gemini answers with prompt-injection filtering and required refusal/error messages
- Accurate source filename and page-number citations
- Personalized study plan generator (`generate_study_plan`) with TXT and PDF downloads
- Four-screen Streamlit UI (`Home`, `Chat`, `Study Plan`, `History`)
- FastAPI REST endpoints (`POST /ask`, `GET /history`) with Swagger UI

## 4. Technology Stack

- **Language:** Python 3.11+
- **Frontend:** Streamlit
- **REST API:** FastAPI + Uvicorn + Pydantic
- **Database:** SQLite (`sqlite3` with foreign keys enabled)
- **PDF Extraction:** PyPDF
- **PDF Export:** ReportLab
- **AI / Embeddings:** Google Gemini API (`google-genai`)
- **Configuration:** `python-dotenv`
- **Testing:** `pytest`, `httpx`

## 5. System Architecture

```text
Streamlit Frontend (app.py)          FastAPI Service (api.py)
            \                                  /
             +--------> Backend Logic <-------+
                        (backend.py)
          /          |           |            \
   SQLite DB     PDF Store   Gemini AI     Study Plan Tool
    (db.py)     (uploads/)    (ai.py)    (generate_study_plan)
```

Both the Streamlit UI and FastAPI endpoints share the exact same backend logic in `backend.py`, persistence in `db.py`, and Gemini integration in `ai.py`.

## 6. Folder Structure

```text
DOCUMIND/
├── .streamlit/
│   └── config.toml
├── docs/
│   ├── BUILD_PROMPTS.md
│   └── SRS.md
├── tests/
│   ├── conftest.py
│   ├── test_ai.py
│   ├── test_api.py
│   ├── test_api_grounding.py
│   ├── test_chunking.py
│   ├── test_history.py
│   ├── test_pdf_extraction.py
│   ├── test_rag.py
│   ├── test_study_plan.py
│   └── test_upload.py
├── uploads/
├── .env.example
├── .gitignore
├── AGENTS.md
├── ai.py
├── api.py
├── app.py
├── backend.py
├── db.py
├── pytest.ini
├── README.md
└── requirements.txt
```

## 7. Installation Instructions

Clone or download the project directory and navigate into it before running the setup steps below.

## 8. Virtual Environment Creation

### Windows

```bat
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 9. Dependency Installation

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 10. Gemini API Key Configuration

Create `.env` from `.env.example` (never commit `.env` or hardcode API keys):

### Windows

```bat
copy .env.example .env
```

### Linux / macOS

```bash
cp .env.example .env
```

Update `GEMINI_API_KEY` in `.env`:

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key | none |
| `GEMINI_MODEL` | Gemini generation model | `gemini-2.5-flash` |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model | `gemini-embedding-001` |
| `DOCUMIND_DB_PATH` | SQLite database path | `documind.db` |
| `DOCUMIND_UPLOAD_DIR` | Uploaded PDF directory | `uploads` |
| `DOCUMIND_CHUNK_SIZE` | Text chunk size (chars) | `1200` |
| `DOCUMIND_CHUNK_OVERLAP` | Chunk overlap (chars) | `150` |
| `DOCUMIND_TOP_K` | Max retrieved chunks | `5` |

## 11. Database Initialization

The SQLite schema (`documents`, `document_chunks`, `chunk_embeddings`, `chat_history`, `chat_sources`) initializes automatically on application startup or first backend call. You can also initialize it manually:

```bash
python -c "import db; db.init_db()"
```

## 12. Running the Streamlit Application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 13. Running the FastAPI Server

```bash
python -m uvicorn api:app --reload
```

- API Base URL: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`

## 14. API Endpoint Examples

### `POST /ask`

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What is the attendance requirement?\"}"
```

Response (`200 OK`):

```json
{
  "answer": "The attendance requirement is 75%.",
  "pages": [5]
}
```

### `GET /history`

```bash
curl "http://localhost:8000/history"
```

Response (`200 OK`):

```json
{
  "history": [
    {
      "id": 1,
      "question": "What is the attendance requirement?",
      "answer": "The attendance requirement is 75%.",
      "created_at": "2026-12-17T09:00:00+00:00",
      "sources": [
        {
          "document_name": "College_Regulations.pdf",
          "page_number": 5
        }
      ]
    }
  ]
}
```

## 15. Testing Instructions

Run all automated unit, RAG, study-plan, and API tests (external Gemini calls are mocked):

```bash
python -m pytest -v
```

To skip integration tests explicitly:

```bash
python -m pytest -v -m "not integration"
```

To run the live Gemini integration test (requires a valid `GEMINI_API_KEY` in your environment and network access):

```bash
python -m pytest -v -m integration
```

## 16. Deployment Instructions (Streamlit Community Cloud)

1. Push the repository to GitHub (verify `.env` and `documind.db` are excluded by `.gitignore`).
2. Create a new app in [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. Under **App Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DOCUMIND_DB_PATH = "documind.db"
DOCUMIND_UPLOAD_DIR = "uploads"
```

**Important Storage Notice:** Streamlit Community Cloud uses an ephemeral filesystem; local `documind.db` and `uploads/` files are **not** guaranteed to survive app restarts or redeployments. For durable production persistence, replace local SQLite and `uploads/` with external managed storage (such as PostgreSQL/Supabase for metadata/chunks and S3/GCS/Cloud Storage for PDFs).

## 17. Limitations

- Scanned or image-only PDFs without embedded text cannot be read without an OCR step.
- When `GEMINI_API_KEY` is missing or left as a placeholder, DOCUMIND automatically uses an offline grounded extractive mode (returning matching excerpts with page citations from retrieved PDF chunks) and keyword retrieval fallback. Set `DOCUMIND_REQUIRE_API_KEY=true` to require a live key instead.
- Live Gemini generation quality and latency depend on API availability, network connectivity, and account quota.
- Local SQLite and `uploads/` storage are ephemeral on Streamlit Community Cloud.

## 18. Future Enhancements

- OCR pipeline (e.g., Tesseract or Vision LLM) for scanned PDFs.
- Persistent cloud database and object storage adapters for multi-user cloud deployments.
- Highlighted PDF page previews next to cited answers.
- Streaming responses in the Streamlit Chat screen.
