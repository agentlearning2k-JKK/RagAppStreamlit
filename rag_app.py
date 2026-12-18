"""
Multi-PDF RAG app using OpenAI GPT-4o-mini + local FAISS.

Run:
    pip install -U streamlit langchain langchain-openai langchain-community \
        langchain-text-splitters pypdf faiss-cpu python-dotenv langsmith openai
    # Set OPENAI_API_KEY in your environment
    streamlit run rag_app.py

The app automatically looks for the two source PDFs beside this script (or in
/mnt/data when running in the supplied environment). You can also upload PDFs
in the sidebar. The assignment/instructions PDF is intentionally not indexed.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Iterable

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from langsmith.wrappers import wrap_openai
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load API credentials from a .env file beside this script.
# Existing environment variables take precedence over values in .env.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# LangSmith observability. LangSmith traces calls; it is not an LLM proxy.
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "multi-pdf-rag").strip()
if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
else:
    os.environ["LANGSMITH_TRACING"] = "false"


# The two research/source PDFs uploaded for this task.
DEFAULT_PDF_NAMES = (
    "JPSP+-+2022+-+114.pdf",
    "Tamil_Cinema_in_21st_Century.pdf",
)
# The assignment brief (Week2_Day4_MultiPDF_RAG_App.pdf) is not a source document
# and is therefore deliberately excluded from the default corpus.

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


def find_default_pdfs() -> list[Path]:
    """Find the two supplied source PDFs beside this script or in /mnt/data."""
    search_dirs = [Path(__file__).resolve().parent, Path("/mnt/data")]
    found: list[Path] = []
    for filename in DEFAULT_PDF_NAMES:
        match = next(
            (directory / filename for directory in search_dirs
             if (directory / filename).is_file()),
            None,
        )
        if match and match not in found:
            found.append(match)
    return found


def load_pdf_paths(paths: Iterable[Path]) -> list[Document]:
    """Load PDFs while preserving source filename and human-readable page number."""
    documents: list[Document] = []
    for pdf_path in paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            # PyPDFLoader page metadata is zero-based; display page numbers as 1-based.
            page.metadata["source"] = pdf_path.name
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
            documents.append(page)
    return documents


def load_uploaded_pdfs(uploaded_files) -> list[Document]:
    """Load Streamlit uploads via temporary files, retaining original filenames."""
    documents: list[Document] = []
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix or ".pdf"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(uploaded.getvalue())
                temp_path = Path(temp.name)
            pages = PyPDFLoader(str(temp_path)).load()
            for page in pages:
                page.metadata["source"] = Path(uploaded.name).name
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
                documents.append(page)
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
    return documents


def corpus_fingerprint(documents: list[Document]) -> str:
    """Stable ID so the app does not rebuild vectors on every rerun."""
    digest = hashlib.sha256()
    for doc in documents:
        digest.update(doc.metadata.get("source", "").encode("utf-8"))
        digest.update(str(doc.metadata.get("page", "")).encode("utf-8"))
        digest.update(doc.page_content.encode("utf-8", errors="ignore"))
    return digest.hexdigest()


def build_vector_store(documents: list[Document], api_key: str) -> tuple[FAISS, int]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No readable text was found in the selected PDFs.")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
    )
    store = FAISS.from_documents(chunks, embeddings)
    return store, len(chunks)


def answer_question(question: str, store: FAISS, api_key: str):
    """Retrieve relevant chunks and answer with explicit evidence boundaries."""
    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_K},
    )
    source_docs = retriever.invoke(question)

    context_parts = []
    for index, doc in enumerate(source_docs, start=1):
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "Unknown")
        context_parts.append(
            f"[Source {index}: {source}, page {page}]\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are a careful research assistant. Answer the user's
question using ONLY the supplied retrieved PDF excerpts.

Rules:
- Do not invent facts or use outside knowledge to fill gaps.
- If the excerpts do not contain enough information, say so clearly.
- Cite every substantive claim inline using [filename, p. N].
- If sources disagree, explicitly describe the conflicting claims and cite
  each one; do not silently choose one.
- Distinguish what the authors report from your own synthesis.
- Be concise but sufficiently detailed. Do not claim that a source says
  something unless that information appears in its excerpt."""

    # wrap_openai automatically sends this model call to LangSmith for tracing.
    # The LangSmith API key is read from .env via LANGSMITH_API_KEY.
    openai_client = wrap_openai(OpenAI(api_key=api_key))
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": f"{system_prompt}\n\nRetrieved excerpts:\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    answer = response.choices[0].message.content or ""
    return answer, source_docs


def main():
    st.set_page_config(
        page_title="Multi-PDF RAG | GPT-4o-mini + FAISS",
        page_icon="📚",
        layout="wide",
    )
    st.title("📚 Multi-PDF Research Assistant")
    st.caption("OpenAI GPT-4o-mini · OpenAI embeddings · Local FAISS · LangSmith tracing")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    with st.sidebar:
        st.header("Configuration")
        if api_key:
            st.success("OPENAI_API_KEY loaded from .env / environment")
        else:
            st.error("OPENAI_API_KEY was not found.")
            st.caption(
                "Create a .env file in the same folder as rag_app.py "
                "and add: OPENAI_API_KEY=your-api-key"
            )

        st.divider()
        st.subheader("LangSmith tracing")
        if LANGSMITH_API_KEY:
            st.success(f"Tracing enabled · {LANGSMITH_PROJECT}")
        else:
            st.warning("LangSmith tracing disabled")
            st.caption("Add LANGSMITH_API_KEY to your .env file.")

        st.divider()
        st.subheader("PDF documents")
        default_paths = find_default_pdfs()
        if default_paths:
            st.write("Detected source PDFs:")
            for path in default_paths:
                st.caption(f"• {path.name}")
        else:
            st.info(
                "The two supplied research PDFs were not found beside the app. "
                "Upload them below."
            )

        uploaded_files = st.file_uploader(
            "Upload PDFs (multiple allowed)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Uploads are added to the detected default research PDFs.",
        )
        st.caption(
            f"Chunk size: {CHUNK_SIZE} · overlap: {CHUNK_OVERLAP} · "
            f"retrieval: top {RETRIEVAL_K}"
        )

        build_clicked = st.button(
            "Build / rebuild knowledge base",
            type="primary",
            use_container_width=True,
            disabled=not bool(api_key),
        )
        clear_clicked = st.button("Clear session index", use_container_width=True)

    if clear_clicked:
        for key in ("vector_store", "corpus_id", "chunk_count", "source_names"):
            st.session_state.pop(key, None)
        st.rerun()

    if build_clicked:
        try:
            with st.spinner("Reading PDFs and creating local FAISS vectors..."):
                docs = load_pdf_paths(default_paths)
                docs.extend(load_uploaded_pdfs(uploaded_files or []))

                if not docs:
                    st.error(
                        "No PDFs found. Put the two research PDFs beside "
                        "rag_app.py or upload them in the sidebar."
                    )
                    st.stop()

                fingerprint = corpus_fingerprint(docs)
                store, count = build_vector_store(docs, api_key)
                st.session_state.vector_store = store
                st.session_state.corpus_id = fingerprint
                st.session_state.chunk_count = count
                st.session_state.source_names = sorted({
                    doc.metadata.get("source", "Unknown")
                    for doc in docs
                })
            st.success(f"Knowledge base ready — indexed {count} chunks.")
        except Exception as exc:
            st.exception(exc)

    if "vector_store" in st.session_state:
        st.divider()
        left, right = st.columns([2, 1])
        with left:
            st.subheader("Ask a question")
            question = st.text_area(
                "Ask across all indexed PDFs",
                placeholder="Example: What factors are discussed as contributing "
                            "to the popularity of Tamil films among young people in Kerala?",
                height=100,
            )
            ask_clicked = st.button(
                "Ask GPT-4o-mini",
                type="primary",
                disabled=not bool(api_key) or not bool(question.strip()),
            )
        with right:
            st.subheader("Knowledge base")
            st.metric("Chunks indexed", st.session_state.chunk_count)
            st.metric("PDFs indexed", len(st.session_state.source_names))
            for name in st.session_state.source_names:
                st.caption(f"📄 {name}")

        if ask_clicked:
            try:
                with st.spinner("Searching the PDFs and drafting an answer..."):
                    answer, retrieved_docs = answer_question(
                        question.strip(),
                        st.session_state.vector_store,
                        api_key,
                    )
                st.subheader("Answer")
                st.markdown(answer)

                # Display deduplicated source locations from the retrieved chunks.
                locations = sorted({
                    (
                        doc.metadata.get("source", "Unknown PDF"),
                        doc.metadata.get("page", "Unknown"),
                    )
                    for doc in retrieved_docs
                }, key=lambda item: (str(item[0]).lower(), str(item[1])))
                st.subheader("Retrieved sources")
                for filename, page in locations:
                    st.caption(f"• {filename} — page {page}")

                with st.expander("Inspect retrieved passages"):
                    for i, doc in enumerate(retrieved_docs, start=1):
                        st.markdown(
                            f"**{i}. {doc.metadata.get('source', 'Unknown PDF')} "
                            f"— page {doc.metadata.get('page', 'Unknown')}**"
                        )
                        st.write(doc.page_content)
                        if i < len(retrieved_docs):
                            st.divider()
            except Exception as exc:
                st.exception(exc)
    else:
        st.info(
            "Build the knowledge base from the sidebar to index the two source "
            "PDFs. Their text is chunked, embedded with OpenAI embeddings, and "
            "stored in an in-memory FAISS index for this Streamlit session."
        )

    st.caption(
        "Privacy note: PDF text is sent to OpenAI for embedding and relevant "
        "retrieved excerpts are sent to GPT-4o-mini when you ask a question. "
        "FAISS retrieval runs locally in this app session. When enabled, LangSmith also receives traced model-call inputs and outputs for observability."
    )


if __name__ == "__main__":
    main()
