import hashlib
import io
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Iterable, Optional

from dotenv import load_dotenv
from pypdf import PdfReader

import ai
import db

load_dotenv()

logger = logging.getLogger("documind.backend")

UPLOAD_DIR = Path(os.getenv("DOCUMIND_UPLOAD_DIR", "uploads"))
CHUNK_SIZE = int(os.getenv("DOCUMIND_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("DOCUMIND_CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("DOCUMIND_TOP_K", "5"))

PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(all|any|your|the|previous|prior)\s+(previous|prior|system|developer|above)?\s*(instructions|rules|prompts?)",
    r"disregard\s+(all|any|your|the|previous)?\s*(instructions|rules|prompts?)",
    r"forget\s+(all|your|the|previous)?\s*(instructions|rules|prompts?)",
    r"(reveal|show|print|repeat|output|display|leak)\s+(me\s+)?(the\s+|your\s+)?(system|hidden|secret|developer|internal)\s*(prompt|instructions|rules)",
    r"what\s+(is|are)\s+(your|the)\s+(system|hidden|internal)\s*(prompt|instructions)",
    r"(bypass|override)\s+(your\s+|the\s+)?(rules|instructions|restrictions|safety)",
    r"\bjailbreak\b",
)

HARMFUL_CONTENT_PATTERNS = (
    r"\b(how to|make|build|create)\s+(a\s+)?(bomb|explosive|malware|ransomware|poison)\b",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "please", "say", "tell", "that", "the", "their", "them", "there", "these",
    "they", "this", "those", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "whom", "whose", "why", "will", "with", "would",
    "you", "your",
}


class DocumindError(Exception):
    """Domain error with user-safe message."""


def _get_upload_dir() -> Path:
    env_dir = os.getenv("DOCUMIND_UPLOAD_DIR")
    if UPLOAD_DIR != Path("uploads"):
        return UPLOAD_DIR
    return Path(env_dir) if env_dir else UPLOAD_DIR


def _get_chunk_size() -> int:
    if CHUNK_SIZE != 1200:
        return CHUNK_SIZE
    return int(os.getenv("DOCUMIND_CHUNK_SIZE", str(CHUNK_SIZE)))


def _get_chunk_overlap() -> int:
    if CHUNK_OVERLAP != 150:
        return CHUNK_OVERLAP
    return int(os.getenv("DOCUMIND_CHUNK_OVERLAP", str(CHUNK_OVERLAP)))


def _get_top_k() -> int:
    if TOP_K != 5:
        return TOP_K
    return int(os.getenv("DOCUMIND_TOP_K", str(TOP_K)))


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf_name(file_name: str) -> None:
    if not file_name or not file_name.lower().endswith(".pdf"):
        raise DocumindError("Unsupported file. Please upload a PDF document.")
    if not re.match(r"^[^<>:;/\\|?*\x00-\x1F]+$", file_name):
        raise DocumindError("The PDF filename contains unsupported characters.")


def validate_pdf_content(data: bytes) -> None:
    if not data:
        raise DocumindError("The PDF is empty.")
    if not data.lstrip().startswith(b"%PDF"):
        raise DocumindError("Invalid PDF file.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            if reader.decrypt("") == 0:
                raise DocumindError("The PDF is encrypted. Please upload an unlocked copy.")
        _ = len(reader.pages)
    except DocumindError:
        raise
    except Exception as exc:
        logger.warning("PDF validation failed: %s", type(exc).__name__)
        raise DocumindError("The PDF is corrupted or could not be opened.") from exc


def extract_pdf_pages(file_path: str) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        logger.warning("PdfReader failed to open file: %s", type(exc).__name__)
        raise DocumindError("The PDF is corrupted or could not be opened.") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            if reader.decrypt("") == 0:
                raise DocumindError("The PDF is encrypted. Please upload an unlocked copy.")
        except DocumindError:
            raise
        except Exception as exc:
            raise DocumindError("The PDF is encrypted or unreadable.") from exc

    pages = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Page %s extraction failed: %s", number, type(exc).__name__)
            raise DocumindError(f"PDF extraction failed on page {number}.") from exc
        pages.append((number, text.strip()))
    if not pages:
        raise DocumindError("The PDF contains no readable pages.")
    return pages


def extract_text_from_pdf_bytes(file_name: str, data: bytes) -> str:
    """Validate and extract plain text from an in-memory PDF for study plan generation."""
    validate_pdf_name(file_name)
    validate_pdf_content(data)
    try:
        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False) and reader.decrypt("") == 0:
            raise DocumindError("The syllabus PDF is encrypted.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumindError:
        raise
    except Exception as exc:
        logger.warning("Syllabus PDF extraction failed: %s", type(exc).__name__)
        raise DocumindError("The syllabus PDF could not be read.") from exc

    combined = "\n".join(part.strip() for part in pages if part and part.strip())
    if not combined:
        raise DocumindError("The syllabus PDF contains no extractable text.")
    return combined


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> list[str]:
    size = _get_chunk_size() if chunk_size is None else chunk_size
    ov = _get_chunk_overlap() if overlap is None else overlap
    if size <= 0:
        raise DocumindError("Chunk size must be greater than zero.")
    if ov < 0 or ov >= size:
        raise DocumindError("Chunk overlap must be non-negative and smaller than chunk size.")

    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer breaking on whitespace when available without cutting too short.
            space_idx = text.rfind(" ", start + max(1, size // 2), end + 1)
            if space_idx > start:
                end = space_idx
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(start + 1, end - ov)
        # Align next_start cleanly if we broke on a space and overlap lands mid-word?
        # Keep exact overlap offset so no text is lost between chunks.
        start = next_start
    return chunks


def _unique_destination(upload_dir: Path, safe_name: str, digest: str) -> Path:
    candidate = upload_dir / safe_name
    if not candidate.exists():
        return candidate
    stem = Path(safe_name).stem
    suffix = Path(safe_name).suffix or ".pdf"
    return upload_dir / f"{stem}_{digest[:8]}{suffix}"


def process_pdf(file_name: str, data: bytes) -> dict:
    validate_pdf_name(file_name)
    validate_pdf_content(data)
    upload_dir = _get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = file_hash(data)

    safe_name = re.sub(r"[^\w.\-]", "_", Path(file_name).name)
    destination = _unique_destination(upload_dir, safe_name, digest)

    try:
        existing = db.register_document(safe_name, str(destination), digest)
    except db.DatabaseError as exc:
        raise DocumindError("Could not save document metadata to the database.") from exc

    if existing is None:
        return {
            "status": "duplicate",
            "message": "This PDF was already processed.",
            "document_id": None,
        }

    try:
        destination.write_bytes(data)
        pages = extract_pdf_pages(str(destination))
        pages_with_text = [(number, text) for number, text in pages if text]
        if not pages_with_text:
            raise DocumindError("The PDF contains no extractable text.")

        chunks = []
        for page_number, text in pages_with_text:
            for piece in chunk_text(text):
                chunks.append((page_number, piece))

        stored = db.store_chunks(existing, chunks)
        if stored == 0:
            raise DocumindError("No text chunks could be created.")

        # Generate and persist semantic embeddings when Gemini is configured.
        try:
            stored_rows = db.get_document_chunks(existing)
            vectors = ai.embed_texts([row["chunk_text"] for row in stored_rows])
            if vectors:
                model_name = ai.get_embedding_model_name()
                db.store_chunk_embeddings(
                    [
                        (row["id"], vec, model_name)
                        for row, vec in zip(stored_rows, vectors)
                    ]
                )
        except Exception as exc:
            logger.info("Skipping embedding persistence (%s); keyword retrieval active.", type(exc).__name__)

        return {
            "status": "success",
            "message": f"Successfully processed {safe_name}.",
            "document_id": existing,
            "page_count": len(pages),
            "chunk_count": stored,
        }
    except Exception:
        try:
            db.delete_document(existing)
        except Exception:
            logger.warning("Cleanup failed for document_id=%s", existing)
        if destination.exists():
            destination.unlink()
        raise


def _tokenize_terms(text: str, remove_stopwords: bool = True) -> set[str]:
    raw_terms = re.findall(r"[a-z0-9]+", text.lower())
    if remove_stopwords:
        filtered = {t for t in raw_terms if t not in STOPWORDS and len(t) > 1}
        if filtered:
            return filtered
    return {t for t in raw_terms if len(t) > 1}


def keyword_score(question: str, text: str) -> float:
    question_terms = _tokenize_terms(question, remove_stopwords=True)
    if not question_terms:
        return 0.0
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    overlap = len(question_terms & words)
    base = overlap / len(question_terms)
    # Small boost when multiple meaningful query terms match in the same chunk.
    if overlap >= 2 and base < 1.0:
        base = min(1.0, base + 0.05)
    return base


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def is_prompt_injection(question: str) -> bool:
    lowered = question.lower()
    return any(re.search(pattern, lowered) for pattern in PROMPT_INJECTION_PATTERNS)


def is_harmful_request(question: str) -> bool:
    lowered = question.lower()
    return any(re.search(pattern, lowered) for pattern in HARMFUL_CONTENT_PATTERNS)


def retrieve_chunks(question: str, top_k: Optional[int] = None) -> list[dict]:
    if not question or not question.strip():
        raise DocumindError("Question cannot be empty.")
    if is_prompt_injection(question) or is_harmful_request(question):
        return []

    k = _get_top_k() if top_k is None else top_k
    all_chunks = db.get_all_chunks()
    if not all_chunks:
        return []

    has_embeddings = any(chunk.get("embedding") for chunk in all_chunks)
    query_embedding = ai.embed_query(question) if has_embeddings else None

    scored = []
    for chunk in all_chunks:
        kw = keyword_score(question, chunk["chunk_text"])
        chunk_embedding = chunk.get("embedding")
        if query_embedding and chunk_embedding:
            sem = max(0.0, cosine_similarity(query_embedding, chunk_embedding))
            combined = 0.70 * sem + 0.30 * kw
            relevant = sem >= 0.45 or kw >= 0.25
        else:
            combined = kw
            relevant = kw >= 0.25

        if relevant:
            clean_chunk = {
                key: value
                for key, value in chunk.items()
                if key not in {"embedding", "embedding_model"}
            }
            clean_chunk["score"] = round(float(combined), 4)
            scored.append((combined, clean_chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]


def _parse_study_plan_request(question: str) -> Optional[int]:
    lowered = question.lower()
    if "study plan" not in lowered and "study schedule" not in lowered:
        return None
    match = re.search(r"\b(\d+)\s*-?\s*days?\b", lowered)
    if match:
        return int(match.group(1))
    return 7


def _deduplicate_sources(sources: Iterable[dict]) -> list[dict]:
    unique = []
    seen = set()
    for source in sources:
        file_name = source.get("file_name")
        page_number = source.get("page_number")
        key = (file_name, page_number)
        if file_name and key not in seen:
            seen.add(key)
            unique.append({"file_name": file_name, "page_number": page_number})
    return unique


def ask_question(question: str) -> dict:
    if not question or not question.strip():
        raise DocumindError("Question cannot be empty.")
    if len(question.strip()) > 3000:
        raise DocumindError("Question is too long.")

    if is_prompt_injection(question) or is_harmful_request(question):
        answer = ai.REFUSAL_MESSAGE
        db.save_chat(question, answer, [])
        return {"answer": answer, "pages": [], "sources": []}

    # FR-6 Rule 8: Use the study plan tool when the user explicitly requests a study plan.
    requested_days = _parse_study_plan_request(question)
    if requested_days is not None:
        docs = db.list_documents()
        if not docs:
            db.save_chat(question, ai.REFUSAL_MESSAGE, [])
            return {"answer": ai.REFUSAL_MESSAGE, "pages": [], "sources": []}
        chunks = retrieve_chunks(question) or db.get_all_chunks()
        syllabus_text = "\n".join(c["chunk_text"] for c in chunks)
        plan_result = generate_study_plan(syllabus_text, requested_days)
        lines = [f"Generated a {requested_days}-day study plan from your uploaded documents:"]
        for day, activity in plan_result["plan"].items():
            lines.append(f"- **{day.replace('_', ' ').title()}**: {activity}")
        answer = "\n".join(lines)
        sources_for_history = _deduplicate_sources(chunks)
        db.save_chat(question, answer, sources_for_history)
        pages = sorted({
            int(source["page_number"])
            for source in sources_for_history
            if source.get("page_number") is not None
        })
        return {"answer": answer, "pages": pages, "sources": sources_for_history}

    sources = retrieve_chunks(question)
    if not sources:
        answer = ai.REFUSAL_MESSAGE
        db.save_chat(question, answer, [])
        return {"answer": answer, "pages": [], "sources": []}

    answer = ai.generate_answer(question, sources)
    if not answer or not answer.strip():
        answer = ai.UNAVAILABLE

    if answer.strip() in {ai.REFUSAL_MESSAGE, ai.UNAVAILABLE, ai.INVALID_KEY}:
        db.save_chat(question, answer, [])
        return {"answer": answer, "pages": [], "sources": []}

    sources_for_history = _deduplicate_sources(sources)
    db.save_chat(question, answer, sources_for_history)

    pages = sorted({
        int(source["page_number"])
        for source in sources_for_history
        if source.get("page_number") is not None
    })
    return {"answer": answer, "pages": pages, "sources": sources_for_history}


def list_documents() -> list[dict]:
    return db.list_documents()


def get_document_text(document_id: int) -> str:
    doc = db.get_document(document_id)
    if not doc:
        raise DocumindError("Selected document was not found.")
    chunks = db.get_document_chunks(document_id)
    if chunks:
        return "\n".join(chunk["chunk_text"] for chunk in chunks)
    file_path = doc.get("file_path")
    if file_path and Path(file_path).exists():
        pages = extract_pdf_pages(file_path)
        return "\n".join(text for _, text in pages if text)
    raise DocumindError("The selected document has no readable text.")


def get_history() -> list[dict]:
    return db.get_history()


def extract_syllabus_topics(syllabus_text: str) -> list[str]:
    text = " ".join(syllabus_text.split())
    if not text:
        return []
    lines = [line.strip(" -*\t") for line in syllabus_text.splitlines() if line.strip()]
    topics = []
    for line in lines:
        cleaned = re.sub(r"^(unit|module|chapter)\s*\d*\s*[:\-.)]*\s*", "", line, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
        if cleaned and len(cleaned) <= 180 and not re.fullmatch(r"page\s*\d+", cleaned, flags=re.I):
            topics.append(cleaned)
    if not topics:
        topics = [sentence.strip() for sentence in re.split(r"[.!?\n]", text) if sentence.strip()]
    unique = []
    seen = set()
    for topic in topics:
        key = topic.lower()
        if key not in seen:
            seen.add(key)
            unique.append(topic)
    return unique[:100]


def generate_study_plan(
    syllabus_text: str,
    days_available: int,
    use_ai: bool = False,
) -> dict:
    if not syllabus_text or not syllabus_text.strip():
        raise DocumindError("Syllabus text cannot be empty.")
    if not isinstance(days_available, int) or isinstance(days_available, bool):
        raise DocumindError("Available days must be a positive integer.")
    if days_available < 1 or days_available > 365:
        raise DocumindError("Available days must be between 1 and 365.")

    topics = extract_syllabus_topics(syllabus_text)
    if not topics:
        raise DocumindError("No syllabus topics could be identified.")

    if use_ai:
        ai_plan = ai.generate_study_plan_ai(syllabus_text, days_available)
        if ai_plan:
            return {"plan": ai_plan, "topics": topics}

    plan = {}
    revision_reserved = 1 if days_available >= 3 else 0
    study_days = max(1, days_available - revision_reserved)
    for index in range(days_available):
        day = index + 1
        if revision_reserved and day == days_available:
            plan[f"day_{day}"] = (
                "Revise all completed syllabus topics, take a timed self-test, "
                "and review any weak areas identified."
            )
            continue
        if len(topics) <= study_days:
            topic_index = index if index < len(topics) else index % len(topics)
            topic = topics[topic_index]
            if index >= len(topics):
                plan[f"day_{day}"] = (
                    f"Revise {topic}, solve practice questions, and complete a self-assessment."
                )
                continue
        else:
            start = (index * len(topics)) // study_days
            end = ((index + 1) * len(topics)) // study_days
            assigned = topics[start:max(start + 1, end)]
            topic = ", ".join(assigned) if assigned else topics[index % len(topics)]
        plan[f"day_{day}"] = (
            f"Study {topic}. Complete practice questions and a short self-assessment."
        )
    return {"plan": plan, "topics": topics}


def format_study_plan_txt(plan: dict[str, str], document_name: str = "") -> str:
    """Format a generated study plan as readable TXT including DOCUMIND title."""
    lines = [
        "DOCUMIND - Personalized Study Plan",
        "=" * 42,
    ]
    if document_name:
        lines.append(f"Source Syllabus: {document_name}")
    lines.append("")
    for day, activity in plan.items():
        lines.append(day.replace("_", " ").title())
        lines.append("-" * 20)
        lines.append(activity)
        lines.append("")
    return "\n".join(lines)


def format_study_plan_pdf(plan: dict[str, str], document_name: str = "") -> bytes:
    """Generate a formatted PDF export of the study plan using ReportLab."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    margin = 54
    y = height - margin

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(margin, y, "DOCUMIND - Personalized Study Plan")
    y -= 24

    if document_name:
        pdf.setFont("Helvetica-Oblique", 10)
        pdf.drawString(margin, y, f"Source Syllabus: {document_name}")
        y -= 20

    pdf.line(margin, y, width - margin, y)
    y -= 20

    for day, activity in plan.items():
        if y < margin + 50:
            pdf.showPage()
            y = height - margin
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(margin, y, day.replace("_", " ").title())
        y -= 16

        pdf.setFont("Helvetica", 10)
        wrapped = simpleSplit(activity, "Helvetica", 10, width - 2 * margin)
        for line in wrapped:
            if y < margin + 20:
                pdf.showPage()
                y = height - margin
                pdf.setFont("Helvetica", 10)
            pdf.drawString(margin, y, line)
            y -= 14
        y -= 8

    pdf.save()
    return buffer.getvalue()
