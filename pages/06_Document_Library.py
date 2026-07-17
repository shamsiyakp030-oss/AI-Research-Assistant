"""
pages/06_Document_Library.py
Simple & Professional Document Library
"""

from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Document Library", page_icon="📚", layout="wide")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

try:
    from utils.database import get_documents
except Exception:
    get_documents = None

st.title("📚 Document Library")
st.caption("Browse and manage uploaded research documents.")

search = st.text_input("🔍 Search documents")

docs = []

if get_documents:
    try:
        docs = get_documents()
    except Exception:
        docs = []

if not docs:
    for f in sorted(UPLOAD_DIR.glob("*")):
        docs.append({
            "filename": f.name,
            "filetype": f.suffix.replace(".", "").upper(),
            "filesize": round(f.stat().st_size / 1024, 2),
            "filepath": str(f),
        })

if search:
    docs = [
        d for d in docs
        if search.lower() in d.get("filename", "").lower()
    ]

if docs:
    df = pd.DataFrame(docs)

    st.metric("Total Documents", len(df))

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Document Details")

    selected = st.selectbox(
        "Select a document",
        df["filename"].tolist(),
    )

    row = df[df["filename"] == selected].iloc[0]

    c1, c2 = st.columns(2)

    with c1:
        st.write("**File Name**")
        st.write(row["filename"])

        st.write("**Type**")
        st.write(row["filetype"])

    with c2:
        st.write("**Size (KB)**")
        st.write(row["filesize"])

        path = Path(row["filepath"])
        if path.exists():
            with open(path, "rb") as f:
                st.download_button(
                    "⬇ Download",
                    f.read(),
                    file_name=path.name,
                    use_container_width=True,
                )

            if st.button("🗑 Delete Document", use_container_width=True):
                path.unlink()
                st.success("Document deleted.")
                st.rerun()

else:
    st.info("No uploaded documents found.")

st.divider()

c1, c2, c3, c4 = st.columns(4)

with c1:
    if st.button("🏠 Home", use_container_width=True):
        st.switch_page("pages/01_Home.py")

with c2:
    if st.button("📤 Upload", use_container_width=True):
        st.switch_page("pages/02_Upload_Documents.py")

with c3:
    if st.button("💬 Chat", use_container_width=True):
        st.switch_page("pages/03_Research_Chat.py")

with c4:
    if st.button("🧰 Tools", use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")
