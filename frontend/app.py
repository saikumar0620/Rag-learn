import os
from pathlib import Path
import sys
from urllib.parse import quote
import requests
import streamlit as st

# Make sure the project root is on sys.path so `from rag...` works on Streamlit Cloud
ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# On Streamlit Cloud, secrets are stored in st.secrets instead of a .env file
try:
    if "GEMINI_API_KEY" in st.secrets and not os.getenv("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

from rag import config  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

# If BACKEND_URL is set (e.g. http://127.0.0.1:8000), Streamlit calls FastAPI.
# Otherwise (like on Streamlit Cloud), it runs RAGPipeline directly.
BACKEND_URL = os.getenv("BACKEND_URL", "").strip().rstrip("/")
TOP_K = config.TOP_K

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚", layout="wide")
st.title("📚 RAG Document Assistant")
st.caption("Upload PDF, TXT, Markdown, or CSV files -> Chunk & Embed -> ChromaDB -> Ask Questions")

http = requests.Session()


@st.cache_resource
def get_local_pipeline():
    return RAGPipeline()


def get_error_message(response):
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def fetch_documents():
    if not BACKEND_URL:
        return get_local_pipeline().vector_store.list_documents()
    try:
        response = http.get(f"{BACKEND_URL}/documents", timeout=5)
        response.raise_for_status()
        return response.json().get("documents", [])
    except requests.RequestException:
        return []


def index_uploaded_file(filename: str, raw_bytes: bytes):
    if not BACKEND_URL:
        result = get_local_pipeline().index_document(raw_bytes=raw_bytes, filename=filename)
        return {"filename": result.filename, "chunks_indexed": result.chunks_indexed}

    response = http.post(
        f"{BACKEND_URL}/upload",
        files={"file": (filename, raw_bytes)},
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(get_error_message(response))
    return response.json()


def delete_indexed_document(source: str):
    if not BACKEND_URL:
        get_local_pipeline().vector_store.delete_document(source)
        return

    response = http.delete(
        f"{BACKEND_URL}/documents/{quote(source, safe='')}",
        timeout=10,
    )
    if not response.ok:
        raise RuntimeError(get_error_message(response))


def ask_question(question: str):
    if not BACKEND_URL:
        result = get_local_pipeline().query(question=question, top_k=TOP_K)
        matches = [
            {
                "text": m.text,
                "source": str(m.metadata.get("source", "unknown")),
                "page": m.metadata.get("page", "?"),
                "distance": round(m.distance, 4),
            }
            for m in result.matches
        ]
        return result.answer, matches

    response = http.post(
        f"{BACKEND_URL}/query",
        json={"question": question, "top_k": TOP_K},
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(get_error_message(response))
    data = response.json()
    return data["answer"], data.get("matches", [])


def show_matches(matches):
    if not matches:
        return
    with st.expander(f"Retrieved Context ({len(matches)} matches)"):
        for index, match in enumerate(matches, start=1):
            st.markdown(
                f"**[{index}] {match['source']}** (page {match['page']}, distance `{match['distance']}`)"
            )
            st.text(match["text"])


# Left sidebar: upload and manage documents
with st.sidebar:
    st.header("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md", "csv"],
        accept_multiple_files=True,
    )

    if st.button("Index Uploaded Files", type="primary", disabled=not uploaded_files):
        for uploaded_file in uploaded_files:
            with st.spinner(f"Indexing {uploaded_file.name}..."):
                try:
                    data = index_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
                    st.success(f"Indexed **{data['filename']}** ({data['chunks_indexed']} chunks)")
                except Exception as exc:
                    st.error(f"Failed to index {uploaded_file.name}: {exc}")

    st.divider()
    st.header("🗂️ Indexed Documents")
    docs = fetch_documents()
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**{doc['source']}**  \n`{doc['file_type']}` • {doc['chunks']} chunks")
            if col2.button("🗑️", key=f"del_{doc['source']}", help=f"Delete {doc['source']}"):
                try:
                    delete_indexed_document(str(doc["source"]))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Delete failed: {exc}")


# Main chat area
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_matches(msg.get("matches", []))

prompt = st.chat_input("Ask a question about your uploaded documents...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching ChromaDB and generating answer..."):
            try:
                answer, matches = ask_question(prompt)
                st.markdown(answer)
                show_matches(matches)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "matches": matches}
                )
            except Exception as exc:
                error_text = f"Error: {exc}"
                st.error(error_text)
                st.session_state.messages.append({"role": "assistant", "content": error_text})
