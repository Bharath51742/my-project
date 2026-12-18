import html
from datetime import datetime

import streamlit as st

import ai
import backend


st.set_page_config(
    page_title="DOCUMIND – Chat With Your PDFs",
    page_icon="📄",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .block-container { padding-top: 2rem; }
    [data-testid="stSidebar"] { background-color: #0b1f3a; }
    [data-testid="stSidebar"] * { color: #f5f7fb; }
    .doc-card {
        background: #ffffff;
        border: 1px solid #dde5ef;
        border-left: 4px solid #1f4e79;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .plan-card {
        background: #ffffff;
        border: 1px solid #dde5ef;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SCREENS = ["Home", "Chat", "Study Plan", "History"]
if "active_screen" not in st.session_state:
    st.session_state["active_screen"] = "Home"
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "study_plan_result" not in st.session_state:
    st.session_state["study_plan_result"] = None
if "study_plan_doc" not in st.session_state:
    st.session_state["study_plan_doc"] = ""


def navigate_to(target: str) -> None:
    st.session_state["active_screen"] = target


def format_timestamp(value: str) -> str:
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return value


def _render_sources(sources: list[dict], pages: list[int] | None = None) -> None:
    if sources:
        st.markdown("**Sources**")
        shown = set()
        for source in sources:
            name = source.get("file_name") or source.get("document_name") or "Unknown document"
            page = source.get("page_number")
            key = (name, page)
            if key not in shown:
                shown.add(key)
                label = f"{name} – Page {page}" if page is not None else name
                st.write(f"- {label}")
    if pages:
        st.caption("Page references: " + ", ".join(map(str, pages)))


with st.sidebar:
    st.title("📄 DOCUMIND")
    st.caption("AI-Powered Chat With Your PDFs")
    selected = st.radio(
        "Navigation",
        SCREENS,
        key="active_screen",
        label_visibility="collapsed",
    )


screen = selected

if screen == "Home":
    st.title("DOCUMIND – Chat With Your PDFs")
    st.write(
        "Upload PDF documents, ask grounded questions with page citations, and generate "
        "personalized study plans using only your uploaded document content."
    )

    st.info(
        "Supported files: Text-based PDF documents (`.pdf`). Multiple uploads are supported. "
        "Empty, corrupted, encrypted, and non-PDF files are rejected."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files to index them for Q&A and study plans.",
    )
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    result = backend.process_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                    if result["status"] == "success":
                        st.success(
                            f"{result['message']} "
                            f"({result['page_count']} pages, {result['chunk_count']} chunks)"
                        )
                    else:
                        st.info(result["message"])
                except backend.DocumindError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The PDF could not be processed.")

    st.subheader("Quick Navigation")
    nav_col1, nav_col2, nav_col3 = st.columns(3)
    with nav_col1:
        st.button("💬 Open Chat", use_container_width=True, on_click=navigate_to, args=("Chat",))
    with nav_col2:
        st.button("📅 Study Plan", use_container_width=True, on_click=navigate_to, args=("Study Plan",))
    with nav_col3:
        st.button("🕘 View History", use_container_width=True, on_click=navigate_to, args=("History",))

    st.subheader("Uploaded Documents")
    try:
        documents = backend.list_documents()
    except Exception:
        documents = []
        st.error("Could not load uploaded documents from the database.")

    if not documents:
        st.info("No documents uploaded yet. Upload a PDF above to get started.")
    else:
        for document in documents:
            safe_name = html.escape(document["file_name"])
            safe_time = html.escape(format_timestamp(document["upload_time"]))
            chunks = document.get("chunk_count", 0)
            st.markdown(
                f"<div class='doc-card'>📄 <b>{safe_name}</b><br>"
                f"<small>Uploaded: {safe_time} &bull; Status: Indexed ({chunks} chunks)</small></div>",
                unsafe_allow_html=True,
            )


elif screen == "Chat":
    st.title("Chat")
    try:
        documents = backend.list_documents()
    except Exception:
        documents = []
        st.error("Could not access the document library.")

    if not documents:
        st.info("Upload at least one PDF on the Home page before asking a question.")
        st.button("⬅️ Go to Home", on_click=navigate_to, args=("Home",))
    else:
        if not st.session_state["chat_messages"]:
            st.info(
                "Ask a question about your uploaded PDFs below. "
                "Answers are strictly grounded in your uploaded documents."
            )
        else:
            for msg in st.session_state["chat_messages"]:
                with st.chat_message("user"):
                    st.write(msg["question"])
                with st.chat_message("assistant"):
                    answer = msg["answer"]
                    if answer in {ai.REFUSAL_MESSAGE, ai.UNAVAILABLE, ai.INVALID_KEY}:
                        st.warning(answer)
                    else:
                        st.write(answer)
                    _render_sources(msg.get("sources", []), msg.get("pages", []))

        with st.form("chat_form", clear_on_submit=True):
            question = st.text_input(
                "Ask a question",
                placeholder="e.g., What is the attendance requirement?",
            )
            submitted = st.form_submit_button("Send", type="primary")

        if submitted:
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Searching documents and generating an answer..."):
                    try:
                        result = backend.ask_question(question)
                        st.session_state["chat_messages"].append(
                            {
                                "question": question.strip(),
                                "answer": result["answer"],
                                "sources": result.get("sources", []),
                                "pages": result.get("pages", []),
                            }
                        )
                        st.rerun()
                    except backend.DocumindError as exc:
                        st.warning(str(exc))
                    except Exception:
                        st.error(ai.UNAVAILABLE)


elif screen == "Study Plan":
    st.title("Personalized Study Plan")
    st.write("Generate a daily study schedule with revision and practice from a syllabus PDF.")

    try:
        uploaded_docs = backend.list_documents()
    except Exception:
        uploaded_docs = []

    source_options = ["Upload a new syllabus PDF"]
    if uploaded_docs:
        source_options.insert(0, "Select from uploaded PDFs")

    source_mode = st.radio("Syllabus source", source_options, horizontal=True)

    selected_doc_id = None
    syllabus_file = None
    if source_mode == "Select from uploaded PDFs":
        doc_choices = {f"{d['file_name']} (ID {d['id']})": d["id"] for d in uploaded_docs}
        chosen_label = st.selectbox("Choose uploaded syllabus PDF", list(doc_choices.keys()))
        selected_doc_id = doc_choices[chosen_label]
        selected_doc_name = chosen_label
    else:
        syllabus_file = st.file_uploader(
            "Select a syllabus PDF",
            type=["pdf"],
            key="syllabus",
        )
        selected_doc_name = syllabus_file.name if syllabus_file else ""

    days = st.number_input(
        "Available preparation days",
        min_value=1,
        max_value=365,
        value=15,
        step=1,
    )

    if st.button("Generate Study Plan", type="primary"):
        try:
            with st.spinner("Creating your personalized study plan..."):
                if source_mode == "Select from uploaded PDFs" and selected_doc_id is not None:
                    text = backend.get_document_text(selected_doc_id)
                elif syllabus_file is not None:
                    text = backend.extract_text_from_pdf_bytes(
                        syllabus_file.name,
                        syllabus_file.getvalue(),
                    )
                else:
                    raise backend.DocumindError("Please select or upload a syllabus PDF.")

                result = backend.generate_study_plan(text, int(days), use_ai=True)
                st.session_state["study_plan_result"] = result
                st.session_state["study_plan_doc"] = selected_doc_name
        except backend.DocumindError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The study plan could not be generated.")

    plan_result = st.session_state.get("study_plan_result")
    if plan_result:
        doc_label = st.session_state.get("study_plan_doc", "")
        st.subheader("Daily Schedule")
        for day, activity in plan_result["plan"].items():
            title = html.escape(day.replace("_", " ").title())
            body = html.escape(activity)
            st.markdown(
                f"<div class='plan-card'><b>{title}</b><br>{body}</div>",
                unsafe_allow_html=True,
            )

        txt_data = backend.format_study_plan_txt(plan_result["plan"], doc_label)
        pdf_data = backend.format_study_plan_pdf(plan_result["plan"], doc_label)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "Download Study Plan (TXT)",
                data=txt_data,
                file_name="DOCUMIND_study_plan.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                "Download Study Plan (PDF)",
                data=pdf_data,
                file_name="DOCUMIND_study_plan.pdf",
                mime="application/pdf",
                use_container_width=True,
            )


else:
    st.title("Chat History")
    try:
        history = backend.get_history()
    except Exception:
        history = []
        st.error("Could not load chat history from the database.")

    if not history:
        st.info("No previous conversations yet. Ask a question on the Chat page to see history here.")
    else:
        for item in history:
            preview = item["question"][:70] + ("..." if len(item["question"]) > 70 else "")
            with st.expander(f"{format_timestamp(item['created_at'])} — {preview}"):
                st.markdown("**Question**")
                st.write(item["question"])
                st.markdown("**Answer**")
                st.write(item["answer"])
                _render_sources(item.get("sources", []))
