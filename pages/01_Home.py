"""
pages/01_Home.py

Simple and professional Home page for the AI Research Assistant.
"""

from __future__ import annotations

import streamlit as st


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Optional project imports
# ---------------------------------------------------------

try:
    from utils.database import count_documents, count_chats, count_notes
except Exception:
    count_documents = None
    count_chats = None
    count_notes = None


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def safe_count(function, default: int = 0) -> int:
    """Run a database count function safely."""
    if function is None:
        return default

    try:
        value = function()
        return int(value or 0)
    except Exception:
        return default


def render_feature_card(
    icon: str,
    title: str,
    description: str,
) -> None:
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.08), transparent 35%),
                radial-gradient(circle at top right, rgba(139, 92, 246, 0.08), transparent 30%);
        }

        .main .block-container {
            max-width: 1280px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .hero {
            padding: 2.8rem 2.5rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 24px;
            background: linear-gradient(
                135deg,
                rgba(37, 99, 235, 0.12),
                rgba(124, 58, 237, 0.08)
            );
            box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
            margin-bottom: 1.6rem;
        }

        .hero-badge {
            display: inline-block;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.12);
            color: #2563eb;
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 1rem;
        }

        .hero h1 {
            margin: 0;
            font-size: clamp(2.2rem, 5vw, 4rem);
            line-height: 1.08;
            letter-spacing: -0.04em;
        }

        .hero p {
            margin-top: 1rem;
            max-width: 760px;
            font-size: 1.08rem;
            line-height: 1.7;
            color: #64748b;
        }

        .section-title {
            margin-top: 2rem;
            margin-bottom: 0.9rem;
        }

        .feature-card {
            min-height: 210px;
            padding: 1.4rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.74);
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .feature-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 16px 38px rgba(15, 23, 42, 0.09);
        }

        .feature-icon {
            font-size: 2rem;
            margin-bottom: 0.6rem;
        }

        .feature-card h3 {
            margin: 0 0 0.55rem 0;
            font-size: 1.1rem;
        }

        .feature-card p {
            margin: 0;
            color: #64748b;
            line-height: 1.55;
        }

        .workflow-step {
            padding: 1rem;
            border-radius: 16px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(255, 255, 255, 0.68);
            text-align: center;
            min-height: 130px;
        }

        .workflow-number {
            width: 38px;
            height: 38px;
            margin: 0 auto 0.65rem auto;
            border-radius: 50%;
            display: grid;
            place-items: center;
            background: #2563eb;
            color: white;
            font-weight: 800;
        }

        .footer-note {
            text-align: center;
            color: #64748b;
            font-size: 0.9rem;
            margin-top: 2.5rem;
        }

        @media (prefers-color-scheme: dark) {
            .feature-card,
            .workflow-step {
                background: rgba(15, 23, 42, 0.72);
            }

            .hero p,
            .feature-card p,
            .footer-note {
                color: #94a3b8;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.title("📚 AI Research Assistant")
    st.caption("Research faster with intelligent document tools.")

    st.markdown("---")

    st.markdown("### Quick Navigation")
    st.page_link("pages/02_Upload_Documents.py", label="Upload Documents", icon="📤")
    st.page_link("pages/03_Research_Chat.py", label="Research Chat", icon="💬")
    st.page_link("pages/04_Research_Tools.py", label="Research Tools", icon="🧰")
    st.page_link("pages/05_Analytics_Dashboard.py", label="Analytics Dashboard", icon="📊")

    st.markdown("---")
    st.info(
        "Upload research documents first, then use Chat and Research Tools "
        "to analyze the content."
    )


# ---------------------------------------------------------
# Hero section
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">AI-Powered Research Workspace</div>
        <h1>Professional AI Research Assistant</h1>
        <p>
            Upload research papers, ask document-based questions, generate summaries,
            extract keywords, translate content, create citations, compare papers,
            analyze research data, and export professional reports.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Main actions
# ---------------------------------------------------------

action_col1, action_col2, action_col3 = st.columns([1, 1, 1])

with action_col1:
    if st.button(
        "📤 Upload Documents",
        use_container_width=True,
        type="primary",
    ):
        st.switch_page("pages/02_Upload_Documents.py")

with action_col2:
    if st.button(
        "💬 Open Research Chat",
        use_container_width=True,
    ):
        st.switch_page("pages/03_Research_Chat.py")

with action_col3:
    if st.button(
        "🧰 Open Research Tools",
        use_container_width=True,
    ):
        st.switch_page("pages/04_Research_Tools.py")


# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

st.markdown('<h2 class="section-title">Workspace Overview</h2>', unsafe_allow_html=True)

document_total = safe_count(count_documents)
chat_total = safe_count(count_chats)
note_total = safe_count(count_notes)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Uploaded Documents", document_total)
metric2.metric("Chat Messages", chat_total)
metric3.metric("Saved Notes", note_total)
metric4.metric("Available Tools", 8)


# ---------------------------------------------------------
# Feature cards
# ---------------------------------------------------------

st.markdown('<h2 class="section-title">Main Features</h2>', unsafe_allow_html=True)

row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)

with row1_col1:
    render_feature_card(
        "📄",
        "Document Analysis",
        "Upload PDF, DOCX, TXT, CSV, XLSX, and presentation files for intelligent processing.",
    )

with row1_col2:
    render_feature_card(
        "💬",
        "Research Chat",
        "Ask natural-language questions and receive answers grounded in your uploaded documents.",
    )

with row1_col3:
    render_feature_card(
        "📝",
        "Smart Summaries",
        "Generate abstracts, executive summaries, short notes, conclusions, and section summaries.",
    )

with row1_col4:
    render_feature_card(
        "🔍",
        "Keyword Extraction",
        "Discover key terms, topics, concepts, and important research phrases automatically.",
    )

row2_col1, row2_col2, row2_col3, row2_col4 = st.columns(4)

with row2_col1:
    render_feature_card(
        "🌐",
        "Translation",
        "Translate research content into multiple languages with automatic language detection.",
    )

with row2_col2:
    render_feature_card(
        "🔊",
        "Text-to-Speech",
        "Convert summaries, notes, translations, and answers into downloadable audio.",
    )

with row2_col3:
    render_feature_card(
        "📊",
        "Research Analytics",
        "Explore publication trends, citations, domains, keywords, authors, and similarity scores.",
    )

with row2_col4:
    render_feature_card(
        "📥",
        "Report Export",
        "Export research results, summaries, comparisons, and notes as PDF or DOCX reports.",
    )


# ---------------------------------------------------------
# Workflow
# ---------------------------------------------------------

st.markdown('<h2 class="section-title">How It Works</h2>', unsafe_allow_html=True)

step1, step2, step3, step4 = st.columns(4)

with step1:
    st.markdown(
        """
        <div class="workflow-step">
            <div class="workflow-number">1</div>
            <strong>Upload</strong>
            <p>Add your research documents.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step2:
    st.markdown(
        """
        <div class="workflow-step">
            <div class="workflow-number">2</div>
            <strong>Process</strong>
            <p>Extract, chunk, embed, and index content.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step3:
    st.markdown(
        """
        <div class="workflow-step">
            <div class="workflow-number">3</div>
            <strong>Analyze</strong>
            <p>Chat, summarize, compare, and visualize.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with step4:
    st.markdown(
        """
        <div class="workflow-step">
            <div class="workflow-number">4</div>
            <strong>Export</strong>
            <p>Download reports, citations, notes, and audio.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Technology section
# ---------------------------------------------------------

st.markdown('<h2 class="section-title">Technology Stack</h2>', unsafe_allow_html=True)

st.write(
    "Built with **Python**, **Streamlit**, **Sentence Transformers**, "
    "**FAISS**, **Transformers**, **BART**, **FLAN-T5**, **Plotly**, "
    "**ReportLab**, **python-docx**, and **gTTS**."
)

st.markdown(
    """
    <div class="footer-note">
        Professional AI Research Assistant · Simple, intelligent, and research-focused
    </div>
    """,
    unsafe_allow_html=True,
)
