"""
app.py

Professional dashboard for the AI Research Assistant.

Run:
    streamlit run app.py

Recommended project structure:
    AI_Research_Assistant/
    ├── app.py
    ├── pages/
    ├── utils/
    │   ├── database.py
    │   ├── vector_store.py
    │   ├── rag.py
    │   ├── semantic_search.py
    │   └── answer_generation.py
    ├── uploads/
    ├── exports/
    └── vector_store/
"""

from __future__ import annotations

import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Professional AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
EXPORT_DIR = BASE_DIR / "exports"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

for directory in (UPLOAD_DIR, EXPORT_DIR, VECTOR_STORE_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# OPTIONAL PROJECT IMPORTS
# ============================================================

DATABASE_AVAILABLE = False
VECTOR_STORE_AVAILABLE = False
DATABASE_ERROR = ""
VECTOR_STORE_ERROR = ""

try:
    from utils.database import (
        count_chats,
        count_documents,
        count_notes,
        create_tables,
        get_documents,
    )

    DATABASE_AVAILABLE = True
except Exception as exc:
    DATABASE_ERROR = str(exc)

try:
    from utils.vector_store import get_store_statistics

    VECTOR_STORE_AVAILABLE = True
except Exception:
    try:
        from utils.vector_store import get_vector_store_stats as get_store_statistics

        VECTOR_STORE_AVAILABLE = True
    except Exception as exc:
        VECTOR_STORE_ERROR = str(exc)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_SESSION_VALUES: dict[str, Any] = {
    "app_initialized": False,
    "selected_page": "Home",
    "theme_mode": "Dark",
    "last_refresh": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dashboard_message": "",
}

for key, value in DEFAULT_SESSION_VALUES.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

if DATABASE_AVAILABLE and not st.session_state.app_initialized:
    try:
        create_tables()
        st.session_state.app_initialized = True
    except Exception as exc:
        DATABASE_ERROR = str(exc)


# ============================================================
# CUSTOM STYLES
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --panel: rgba(18, 24, 38, 0.84);
        --panel-soft: rgba(26, 34, 52, 0.72);
        --border: rgba(148, 163, 184, 0.16);
        --text-main: #f8fafc;
        --text-muted: #94a3b8;
        --accent: #7c3aed;
        --accent-soft: #a78bfa;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(124, 58, 237, 0.16), transparent 30%),
            radial-gradient(circle at top right, rgba(14, 165, 233, 0.12), transparent 28%),
            linear-gradient(180deg, #08111f 0%, #0f172a 45%, #111827 100%);
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(8, 17, 31, 0.98), rgba(15, 23, 42, 0.98));
        border-right: 1px solid var(--border);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 17, 31, 0.35);
        backdrop-filter: blur(12px);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 2rem 2.1rem;
        border: 1px solid var(--border);
        border-radius: 24px;
        background:
            linear-gradient(135deg, rgba(124, 58, 237, 0.20), rgba(14, 165, 233, 0.08)),
            var(--panel);
        box-shadow: 0 20px 50px rgba(2, 6, 23, 0.32);
        margin-bottom: 1.4rem;
    }

    .hero-title {
        font-size: clamp(2rem, 4vw, 3.7rem);
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -0.045em;
        color: var(--text-main);
        margin-bottom: 0.8rem;
    }

    .hero-title span {
        background: linear-gradient(90deg, #c4b5fd, #7dd3fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        max-width: 820px;
        color: var(--text-muted);
        font-size: 1.05rem;
        line-height: 1.75;
        margin: 0;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-top: 1.15rem;
        padding: 0.48rem 0.8rem;
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.10);
        color: #a7f3d0;
        font-size: 0.84rem;
        font-weight: 600;
    }

    .metric-card {
        min-height: 148px;
        padding: 1.2rem 1.2rem 1rem 1.2rem;
        border: 1px solid var(--border);
        border-radius: 20px;
        background: var(--panel);
        box-shadow: 0 12px 35px rgba(2, 6, 23, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(167, 139, 250, 0.36);
    }

    .metric-icon {
        font-size: 1.65rem;
        margin-bottom: 0.55rem;
    }

    .metric-label {
        color: var(--text-muted);
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        font-weight: 700;
    }

    .metric-value {
        color: var(--text-main);
        font-size: 2rem;
        line-height: 1.2;
        font-weight: 800;
        margin-top: 0.22rem;
    }

    .metric-caption {
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 0.35rem;
    }

    .section-card {
        padding: 1.35rem;
        border: 1px solid var(--border);
        border-radius: 20px;
        background: var(--panel);
        box-shadow: 0 12px 35px rgba(2, 6, 23, 0.22);
        margin-bottom: 1rem;
    }

    .section-title {
        color: var(--text-main);
        font-size: 1.15rem;
        font-weight: 750;
        margin-bottom: 0.3rem;
    }

    .section-subtitle {
        color: var(--text-muted);
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }

    .quick-card {
        min-height: 155px;
        padding: 1.15rem;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: var(--panel-soft);
    }

    .quick-card h4 {
        color: var(--text-main);
        margin: 0 0 0.45rem 0;
    }

    .quick-card p {
        color: var(--text-muted);
        font-size: 0.88rem;
        line-height: 1.55;
        margin: 0;
    }

    .activity-row {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.78rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.10);
    }

    .activity-row:last-child {
        border-bottom: none;
    }

    .activity-name {
        color: var(--text-main);
        font-weight: 650;
        overflow-wrap: anywhere;
    }

    .activity-meta {
        color: var(--text-muted);
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }

    .badge {
        height: fit-content;
        padding: 0.3rem 0.58rem;
        border-radius: 999px;
        background: rgba(124, 58, 237, 0.15);
        color: #c4b5fd;
        font-size: 0.73rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .system-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        padding: 0.72rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.10);
    }

    .system-row:last-child {
        border-bottom: none;
    }

    .system-label {
        color: var(--text-muted);
    }

    .system-value {
        color: var(--text-main);
        font-weight: 650;
        text-align: right;
    }

    .footer {
        margin-top: 2rem;
        padding: 1.2rem 0 0.2rem 0;
        border-top: 1px solid var(--border);
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 12px;
        font-weight: 700;
        border: 1px solid rgba(167, 139, 250, 0.28);
    }

    div[data-testid="stMetric"] {
        background: transparent;
    }

    @media (max-width: 768px) {
        .hero {
            padding: 1.45rem;
        }

        .metric-card {
            min-height: 128px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_call(function, default: Any = 0, *args, **kwargs) -> Any:
    """Run a function safely and return a fallback value on failure."""

    try:
        return function(*args, **kwargs)
    except Exception:
        return default


def format_number(value: Any) -> str:
    """Format dashboard numbers with commas."""

    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def get_dashboard_counts() -> tuple[int, int, int]:
    """Return document, chat, and note counts."""

    if not DATABASE_AVAILABLE:
        return 0, 0, 0

    documents = safe_call(count_documents, 0)
    chats = safe_call(count_chats, 0)
    notes = safe_call(count_notes, 0)

    return int(documents or 0), int(chats or 0), int(notes or 0)


def get_recent_documents(limit: int = 5) -> list[dict[str, Any]]:
    """Return recent documents in a normalized format."""

    if not DATABASE_AVAILABLE:
        return []

    records = safe_call(get_documents, [], limit=limit)

    if not records:
        records = safe_call(get_documents, [])

    normalized: list[dict[str, Any]] = []

    for record in list(records or [])[:limit]:
        if isinstance(record, dict):
            normalized.append(record)
        elif hasattr(record, "keys"):
            normalized.append(dict(record))
        elif isinstance(record, (tuple, list)):
            normalized.append(
                {
                    "id": record[0] if len(record) > 0 else None,
                    "filename": record[1] if len(record) > 1 else "Untitled document",
                    "file_type": record[2] if len(record) > 2 else "file",
                    "uploaded_at": record[-1] if record else "",
                }
            )

    return normalized


def get_vector_status() -> dict[str, Any]:
    """Return normalized vector-store status information."""

    if not VECTOR_STORE_AVAILABLE:
        return {
            "status": "Unavailable",
            "vectors": 0,
            "documents": 0,
        }

    try:
        stats = get_store_statistics()

        if not isinstance(stats, dict):
            stats = {}

        return {
            "status": "Ready",
            "vectors": stats.get(
                "total_vectors",
                stats.get("vector_count", stats.get("total_chunks", 0)),
            ),
            "documents": stats.get(
                "total_documents",
                stats.get("document_count", 0),
            ),
        }
    except Exception:
        return {
            "status": "Not initialized",
            "vectors": 0,
            "documents": 0,
        }


def detect_device() -> str:
    """Detect whether CUDA is available."""

    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"CUDA · {name}"

        return "CPU"
    except Exception:
        return "CPU"


def file_type_from_record(record: dict[str, Any]) -> str:
    """Return a readable file type."""

    value = (
        record.get("file_type")
        or record.get("type")
        or record.get("extension")
        or "FILE"
    )

    return str(value).replace(".", "").upper()


def document_name(record: dict[str, Any]) -> str:
    """Return the best document name."""

    return str(
        record.get("filename")
        or record.get("file_name")
        or record.get("name")
        or record.get("title")
        or "Untitled document"
    )


def document_date(record: dict[str, Any]) -> str:
    """Return a readable document date."""

    value = (
        record.get("uploaded_at")
        or record.get("created_at")
        or record.get("date")
        or "Recently added"
    )

    return str(value)


def render_metric_card(
    icon: str,
    label: str,
    value: str,
    caption: str,
) -> None:
    """Render a custom metric card."""

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 📚 AI Research Assistant")
    st.caption("Professional document intelligence workspace")

    st.markdown("---")

    st.markdown("### Workspace")

    st.page_link("app.py", label="Home Dashboard", icon="🏠")

    page_files = [
        ("pages/01_Home.py", "Home", "🏠"),
        ("pages/02_Upload_Documents.py", "Upload Documents", "📄"),
        ("pages/03_Research_Chat.py", "Research Chat", "💬"),
        ("pages/04_Research_Tools.py", "Research Tools", "🧰"),
        ("pages/05_Analytics_Dashboard.py", "Analytics Dashboard", "📊"),
        ("pages/06_Document_Library.py", "Document Library", "📂"),
        ("pages/07_Settings.py", "Settings", "⚙️"),
        ("pages/08_About.py", "About", "ℹ️"),
    ]

    for page_path, label, icon in page_files:
        if (BASE_DIR / page_path).exists():
            st.page_link(page_path, label=label, icon=icon)

    st.markdown("---")

    vector_status = get_vector_status()

    st.markdown("### System Status")

    database_label = "Connected" if DATABASE_AVAILABLE else "Unavailable"
    database_icon = "🟢" if DATABASE_AVAILABLE else "🔴"

    vector_label = vector_status["status"]
    vector_icon = "🟢" if vector_label == "Ready" else "🟠"

    st.caption(f"{database_icon} Database: {database_label}")
    st.caption(f"{vector_icon} Vector store: {vector_label}")
    st.caption(f"🖥️ Device: {detect_device()}")

    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.session_state.last_refresh = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        st.rerun()

    st.caption(f"Last refreshed: {st.session_state.last_refresh}")


# ============================================================
# DASHBOARD DATA
# ============================================================

document_count, chat_count, note_count = get_dashboard_counts()
vector_status = get_vector_status()
recent_documents = get_recent_documents(limit=5)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">
            Professional <span>AI Research Assistant</span>
        </div>
        <p class="hero-subtitle">
            Upload research documents, search them semantically, ask grounded
            questions, generate summaries, extract insights, compare papers,
            create citations, translate content, and manage research notes
            from one professional workspace.
        </p>
        <div class="status-pill">
            ● Research workspace ready
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# METRIC CARDS
# ============================================================

metric_columns = st.columns(5)

with metric_columns[0]:
    render_metric_card(
        "📄",
        "Documents",
        format_number(document_count),
        "Saved research files",
    )

with metric_columns[1]:
    render_metric_card(
        "💬",
        "Chat Records",
        format_number(chat_count),
        "Stored conversations",
    )

with metric_columns[2]:
    render_metric_card(
        "📝",
        "Research Notes",
        format_number(note_count),
        "Saved insights",
    )

with metric_columns[3]:
    render_metric_card(
        "🧠",
        "Vector Chunks",
        format_number(vector_status["vectors"]),
        "FAISS indexed chunks",
    )

with metric_columns[4]:
    render_metric_card(
        "⚡",
        "Compute",
        "GPU" if detect_device().startswith("CUDA") else "CPU",
        detect_device(),
    )


# ============================================================
# QUICK ACTIONS
# ============================================================

st.markdown("## Quick Actions")
st.caption("Open the most frequently used research workflows.")

quick_columns = st.columns(4)

quick_actions = [
    (
        "📄",
        "Upload Documents",
        "Add PDF, DOCX, TXT, CSV, XLSX, or PPTX research files.",
        "pages/02_Upload_Documents.py",
    ),
    (
        "💬",
        "Ask Research Questions",
        "Use RAG to generate answers grounded in your uploaded documents.",
        "pages/03_Research_Chat.py",
    ),
    (
        "🧰",
        "Research Tools",
        "Summarize, translate, extract keywords, compare papers, and cite.",
        "pages/04_Research_Tools.py",
    ),
    (
        "📊",
        "View Analytics",
        "Explore document statistics, keywords, sources, and research activity.",
        "pages/05_Analytics_Dashboard.py",
    ),
]

for column, (icon, title, description, target) in zip(
    quick_columns,
    quick_actions,
):
    with column:
        st.markdown(
            f"""
            <div class="quick-card">
                <div style="font-size:1.55rem;margin-bottom:0.45rem;">{icon}</div>
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if (BASE_DIR / target).exists():
            st.page_link(
                target,
                label=f"Open {title}",
                use_container_width=True,
            )
        else:
            st.button(
                f"{title} page not found",
                disabled=True,
                use_container_width=True,
                key=f"missing_{target}",
            )


# ============================================================
# RECENT DOCUMENTS AND SYSTEM INFORMATION
# ============================================================

left_column, right_column = st.columns([1.65, 1])

with left_column:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Recent Documents</div>
            <div class="section-subtitle">
                The most recently saved research documents.
            </div>
        """,
        unsafe_allow_html=True,
    )

    if recent_documents:
        for record in recent_documents:
            st.markdown(
                f"""
                <div class="activity-row">
                    <div>
                        <div class="activity-name">
                            {document_name(record)}
                        </div>
                        <div class="activity-meta">
                            {document_date(record)}
                        </div>
                    </div>
                    <div class="badge">
                        {file_type_from_record(record)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "No documents are available yet. Open the Upload Documents page "
            "to add your first research file."
        )

    st.markdown("</div>", unsafe_allow_html=True)

with right_column:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">System Information</div>
            <div class="section-subtitle">
                Current backend and runtime status.
            </div>
        """,
        unsafe_allow_html=True,
    )

    system_items = [
        ("Python", platform.python_version()),
        ("Operating System", platform.system()),
        ("Database", "Ready" if DATABASE_AVAILABLE else "Unavailable"),
        ("Vector Store", str(vector_status["status"])),
        ("Indexed Documents", format_number(vector_status["documents"])),
        ("Device", detect_device()),
        ("Streamlit", st.__version__),
    ]

    for label, value in system_items:
        st.markdown(
            f"""
            <div class="system-row">
                <div class="system-label">{label}</div>
                <div class="system-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# PROJECT HEALTH
# ============================================================

st.markdown("## Project Health")

health_columns = st.columns(3)

with health_columns[0]:
    if DATABASE_AVAILABLE:
        st.success("Database module loaded successfully.")
    else:
        st.error("Database module is unavailable.")
        if DATABASE_ERROR:
            st.caption(DATABASE_ERROR)

with health_columns[1]:
    if VECTOR_STORE_AVAILABLE:
        st.success("Vector store module loaded successfully.")
    else:
        st.warning("Vector store statistics are unavailable.")
        if VECTOR_STORE_ERROR:
            st.caption(VECTOR_STORE_ERROR)

with health_columns[2]:
    required_folders_ready = all(
        directory.exists()
        for directory in (UPLOAD_DIR, EXPORT_DIR, VECTOR_STORE_DIR)
    )

    if required_folders_ready:
        st.success("Project storage folders are ready.")
    else:
        st.error("One or more project folders are missing.")


# ============================================================
# GETTING STARTED
# ============================================================

with st.expander("Getting Started", expanded=False):
    st.markdown(
        """
        1. Open **Upload Documents** and add one or more research files.
        2. Confirm that document chunks are added to the FAISS vector store.
        3. Open **Research Chat** and ask a document-related question.
        4. Review the generated answer, confidence level, and sources.
        5. Use **Research Tools** for summaries, citations, keywords,
           translation, comparison, and literature review generation.
        6. Use **Analytics Dashboard** to inspect research activity.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    f"""
    <div class="footer">
        Professional AI Research Assistant · Streamlit · FAISS ·
        Sentence Transformers · FLAN-T5<br>
        Dashboard loaded {datetime.now().strftime("%d %B %Y, %I:%M %p")}
    </div>
    """,
    unsafe_allow_html=True,
)
