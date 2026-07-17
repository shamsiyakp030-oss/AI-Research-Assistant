"""
pages/08_About.py
Simple & Professional About Page
"""

import streamlit as st

st.set_page_config(
    page_title="About",
    page_icon="ℹ️",
    layout="wide"
)

st.title("ℹ️ About")
st.caption("Professional AI Research Assistant")

st.markdown("""
## 📚 Project Overview

The **Professional AI Research Assistant** is an intelligent document analysis platform
designed to help students, researchers, and professionals work with research papers more efficiently.

It combines Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG),
semantic search, summarization, translation, visualization, and report generation
into a single Streamlit application.
""")

st.divider()

st.subheader("✨ Main Features")

features = [
    "📄 Upload and manage research documents",
    "💬 AI-powered research chat",
    "📝 Automatic document summarization",
    "🔑 Keyword extraction",
    "📚 Literature review generation",
    "⚖️ Research paper comparison",
    "🔖 Citation generation",
    "🌐 Multi-language translation",
    "🔊 Text-to-Speech",
    "📊 Analytics dashboard",
    "📈 Research visualizations",
    "📄 PDF & DOCX report generation",
]

for item in features:
    st.markdown(f"- {item}")

st.divider()

st.subheader("🛠 Technology Stack")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
**Programming**

- Python
- Streamlit

**AI**

- Transformers
- Sentence Transformers
- FAISS
- Torch
""")

with col2:
    st.markdown("""
**Libraries**

- Pandas
- Plotly
- Matplotlib
- ReportLab
- python-docx
- gTTS
""")

st.divider()

st.subheader("📂 Application Pages")

pages = [
    "🏠 Home",
    "📤 Upload Documents",
    "💬 Research Chat",
    "🧰 Research Tools",
    "📊 Analytics Dashboard",
    "📚 Document Library",
    "⚙️ Settings",
    "ℹ️ About",
]

for page in pages:
    st.write(page)

st.divider()

st.subheader("👩‍💻 Developer")

st.markdown("""
**Project:** Professional AI Research Assistant

**Developer:** Shamsiya KP

**Role:** AI & Data Science Student

This application demonstrates practical use of AI models,
semantic search, NLP, document analysis,
and modern Streamlit application development.
""")

st.divider()

st.subheader("📌 Version")

st.success("Version 1.0")

st.write("Last Updated: July 2026")

st.divider()

st.subheader("🙏 Acknowledgements")

st.markdown("""
This project uses several open-source technologies including:

- Hugging Face Transformers
- Sentence Transformers
- FAISS
- Streamlit
- Plotly
- Pandas
- PyTorch
""")

st.divider()

c1,c2,c3,c4 = st.columns(4)

with c1:
    if st.button("🏠 Home",use_container_width=True):
        st.switch_page("pages/01_Home.py")

with c2:
    if st.button("📤 Upload",use_container_width=True):
        st.switch_page("pages/02_Upload_Documents.py")

with c3:
    if st.button("💬 Chat",use_container_width=True):
        st.switch_page("pages/03_Research_Chat.py")

with c4:
    if st.button("🧰 Tools",use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")

st.divider()

st.caption("© 2026 Professional AI Research Assistant")
