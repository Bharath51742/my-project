from contextlib import asynccontextmanager
import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import backend
from db import init_db

load_dotenv()

logger = logging.getLogger("documind.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="DOCUMIND API",
    description="Grounded PDF question answering REST API",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=3000)


class AskResponse(BaseModel):
    answer: str
    pages: list[int]


class HistorySource(BaseModel):
    document_name: str
    page_number: int | None = None


class HistoryEntry(BaseModel):
    id: int | None = None
    question: str
    answer: str
    created_at: str
    sources: list[HistorySource] = Field(default_factory=list)


class HistoryResponse(BaseModel):
    history: list[HistoryEntry]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = backend.ask_question(request.question)
        return AskResponse(
            answer=result["answer"],
            pages=result.get("pages", []),
        )
    except backend.DocumindError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error in POST /ask")
        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred.",
        ) from exc


@app.get("/history", response_model=HistoryResponse)
def history():
    try:
        return {"history": backend.get_history()}
    except Exception as exc:
        logger.exception("Unexpected error in GET /history")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve chat history.",
        ) from exc
