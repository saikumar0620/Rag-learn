from __future__ import annotations

import os
from urllib.parse import quote
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TOP_K = int(os.getenv("TOP_K", "5"))

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚", layout="wide")
st.title("📚 RAG Document Assistant")
st.caption("Upload PDF, TXT, Markdown, or CSV files -> Chunk & Embed -> ChromaDB -> Ask Questions")

http = requests.Session()


def _error_detail(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except ValueError:
        return resp.text


def fetch_documents() -> list[dict]:
    try:
        resp = http.get(f"{BACKEND_URL}/documents", timeout=5)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except requests.RequestException:
        return []


def render_matches(matches: list[dict]) -> None:
    if not matches:
        return
    with st.expander(f"Retrieved Context ({len(matches)} matches)"):
        for idx, match in enumerate(matches, start=1):
            st.markdown(
                f"**[{idx}] {match['source']}** (page {match['page']}, distance `{match['distance']}`)"
            )
            st.text(match["text"])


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
                    resp = http.post(
                        f"{BACKEND_URL}/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                        timeout=120,
                    )
                    if resp.ok:
                        data = resp.json()
                        st.success(f"Indexed **{data['filename']}** ({data['chunks_indexed']} chunks)")
                    else:
                        st.error(f"Failed to index {uploaded_file.name}: {_error_detail(resp)}")
                except requests.RequestException as exc:
                    st.error(f"Request failed for {uploaded_file.name}: {exc}")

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
                    del_resp = http.delete(
                        f"{BACKEND_URL}/documents/{quote(str(doc['source']), safe='')}",
                        timeout=10,
                    )
                    if del_resp.ok:
                        st.rerun()
                    else:
                        st.error(_error_detail(del_resp))
                except requests.RequestException as exc:
                    st.error(f"Delete failed: {exc}")


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_matches(msg.get("matches", []))

if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching ChromaDB and generating answer..."):
            try:
                resp = http.post(
                    f"{BACKEND_URL}/query",
                    json={"question": prompt, "top_k": TOP_K},
                    timeout=60,
                )
                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    matches = data.get("matches", [])
                    st.markdown(answer)
                    render_matches(matches)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "matches": matches}
                    )
                else:
                    err = f"Error: {_error_detail(resp)}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})
            except requests.RequestException as exc:
                err = f"Request error: {exc}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
