"""
pages/04_Research_Tools.py

Simple and professional Research Tools page for the
Professional AI Research Assistant.

This page integrates:
- Summarization
- Keyword extraction
- Literature review generation
- Research paper comparison
- Citation generation
- Translation
- Text-to-speech
- PDF/DOCX report export
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Research Tools",
    page_icon="🧰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Optional utility imports
# ---------------------------------------------------------

try:
    from utils.summarizer import summarize_text
except Exception:
    summarize_text = None

try:
    from utils.keyword_extractor import extract_keywords
except Exception:
    extract_keywords = None

try:
    from utils.literature_review_generator import generate_literature_review
except Exception:
    generate_literature_review = None

try:
    from utils.research_paper_comparison import compare_papers
except Exception:
    compare_papers = None

try:
    from utils.citation_generator import generate_citation
except Exception:
    generate_citation = None

try:
    from utils.translator import translate_text, translate_text_only
except Exception:
    translate_text = None
    translate_text_only = None

try:
    from utils.voice import text_to_speech, read_audio_bytes
except Exception:
    text_to_speech = None
    read_audio_bytes = None

try:
    from utils.report_generator import (
        generate_pdf_report,
        generate_docx_report,
    )
except Exception:
    generate_pdf_report = None
    generate_docx_report = None


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def show_missing_module(module_name: str) -> None:
    st.warning(
        f"`{module_name}` is not available. "
        f"Check that the file exists inside the `utils` folder "
        f"and that all required packages are installed."
    )


def get_text_result(value: Any) -> str:
    """Convert utility output into displayable text."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    for attribute in (
        "summary",
        "translated_text",
        "review",
        "citation",
        "result",
        "text",
    ):
        if hasattr(value, attribute):
            item = getattr(value, attribute)
            if item is not None:
                return str(item)

    if isinstance(value, dict):
        for key in (
            "summary",
            "translated_text",
            "review",
            "citation",
            "answer",
            "result",
            "text",
        ):
            if key in value:
                return str(value[key])

    if isinstance(value, (list, tuple, set)):
        return "\n".join(f"- {item}" for item in value)

    return str(value)


def call_summarizer(text: str, style: str) -> str:
    if summarize_text is None:
        raise RuntimeError("Summarizer module is unavailable.")

    attempts = [
        lambda: summarize_text(text, summary_type=style.lower()),
        lambda: summarize_text(text, style=style.lower()),
        lambda: summarize_text(text),
    ]

    last_error = None

    for attempt in attempts:
        try:
            return get_text_result(attempt())
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(last_error or "Summarization failed.")


def call_keyword_extractor(text: str, top_n: int) -> str:
    if extract_keywords is None:
        raise RuntimeError("Keyword extractor module is unavailable.")

    attempts = [
        lambda: extract_keywords(text, top_n=top_n),
        lambda: extract_keywords(text, num_keywords=top_n),
        lambda: extract_keywords(text),
    ]

    last_error = None

    for attempt in attempts:
        try:
            value = attempt()

            if isinstance(value, list):
                items = []

                for item in value:
                    if isinstance(item, (list, tuple)) and item:
                        items.append(str(item[0]))
                    elif isinstance(item, dict):
                        items.append(
                            str(
                                item.get("keyword")
                                or item.get("term")
                                or item
                            )
                        )
                    else:
                        items.append(str(item))

                return "\n".join(
                    f"{index}. {keyword}"
                    for index, keyword in enumerate(items[:top_n], start=1)
                )

            return get_text_result(value)

        except TypeError as exc:
            last_error = exc

    raise RuntimeError(last_error or "Keyword extraction failed.")


def call_literature_review(text: str) -> str:
    if generate_literature_review is None:
        raise RuntimeError("Literature review module is unavailable.")

    attempts = [
        lambda: generate_literature_review(text),
        lambda: generate_literature_review([text]),
        lambda: generate_literature_review(papers=[text]),
    ]

    last_error = None

    for attempt in attempts:
        try:
            return get_text_result(attempt())
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(last_error or "Literature review generation failed.")


def call_comparison(paper_one: str, paper_two: str) -> str:
    if compare_papers is None:
        raise RuntimeError("Research comparison module is unavailable.")

    attempts = [
        lambda: compare_papers(paper_one, paper_two),
        lambda: compare_papers([paper_one, paper_two]),
        lambda: compare_papers(
            papers=[
                {"title": "Paper 1", "text": paper_one},
                {"title": "Paper 2", "text": paper_two},
            ]
        ),
    ]

    last_error = None

    for attempt in attempts:
        try:
            return get_text_result(attempt())
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(last_error or "Paper comparison failed.")


def call_citation_generator(
    title: str,
    authors: str,
    year: str,
    source: str,
    style: str,
    doi: str,
    url: str,
) -> str:
    if generate_citation is None:
        raise RuntimeError("Citation generator module is unavailable.")

    metadata = {
        "title": title,
        "authors": authors,
        "year": year,
        "journal": source,
        "source": source,
        "doi": doi,
        "url": url,
    }

    attempts = [
        lambda: generate_citation(metadata, style=style),
        lambda: generate_citation(
            title=title,
            authors=authors,
            year=year,
            source=source,
            style=style,
            doi=doi,
            url=url,
        ),
        lambda: generate_citation(metadata),
    ]

    last_error = None

    for attempt in attempts:
        try:
            return get_text_result(attempt())
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(last_error or "Citation generation failed.")


def call_translation(
    text: str,
    source_language: str,
    target_language: str,
    engine: str,
) -> str:
    if translate_text_only is not None:
        return translate_text_only(
            text=text,
            source_language=source_language,
            target_language=target_language,
            engine=engine,
        )

    if translate_text is not None:
        return get_text_result(
            translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                engine=engine,
            )
        )

    raise RuntimeError("Translator module is unavailable.")


def create_audio(
    text: str,
    language: str,
    engine: str,
) -> tuple[bytes, str, str]:
    if text_to_speech is None:
        raise RuntimeError("Voice module is unavailable.")

    audio_path = text_to_speech(
        text=text,
        language=language,
        engine=engine,
    )

    path = Path(str(audio_path))

    if read_audio_bytes is not None:
        audio_data = read_audio_bytes(path)
    else:
        audio_data = path.read_bytes()

    mime = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"

    return audio_data, path.name, mime


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .main .block-container {
            max-width: 1300px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .tool-header {
            padding: 1.8rem 2rem;
            border-radius: 20px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: linear-gradient(
                135deg,
                rgba(37, 99, 235, 0.11),
                rgba(124, 58, 237, 0.08)
            );
            margin-bottom: 1.4rem;
        }

        .tool-header h1 {
            margin: 0;
            letter-spacing: -0.03em;
        }

        .tool-header p {
            margin: 0.7rem 0 0 0;
            color: #64748b;
            line-height: 1.6;
        }

        .result-box {
            padding: 1rem;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(148, 163, 184, 0.06);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.title("🧰 Research Tools")
    st.caption("Analyze, transform, and export research content.")

    st.markdown("---")

    st.page_link(
        "pages/01_Home.py",
        label="Home",
        icon="🏠",
    )
    st.page_link(
        "pages/02_Upload_Documents.py",
        label="Upload Documents",
        icon="📤",
    )
    st.page_link(
        "pages/03_Research_Chat.py",
        label="Research Chat",
        icon="💬",
    )
    st.page_link(
        "pages/05_Analytics_Dashboard.py",
        label="Analytics Dashboard",
        icon="📊",
    )

    st.markdown("---")
    st.info(
        "Paste research text into any tool. "
        "For best results, use clean text copied from your paper."
    )


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
    """
    <div class="tool-header">
        <h1>Research Tools</h1>
        <p>
            Summarize papers, extract keywords, generate literature reviews,
            compare research, create citations, translate content, generate audio,
            and export reports.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Tool tabs
# ---------------------------------------------------------

tabs = st.tabs(
    [
        "📝 Summarizer",
        "🔑 Keywords",
        "📚 Literature Review",
        "⚖️ Paper Comparison",
        "🔖 Citation",
        "🌐 Translator",
        "🔊 Text-to-Speech",
        "📄 Report Export",
    ]
)


# ---------------------------------------------------------
# Summarizer
# ---------------------------------------------------------

with tabs[0]:
    st.subheader("Document Summarizer")

    summary_style = st.selectbox(
        "Summary type",
        [
            "General",
            "Executive",
            "Abstract",
            "Short Notes",
            "Conclusion",
        ],
        key="summary_style",
    )

    summary_input = st.text_area(
        "Research text",
        height=280,
        placeholder="Paste your abstract, section, or full research text here.",
        key="summary_input",
    )

    if st.button(
        "Generate Summary",
        type="primary",
        key="generate_summary",
    ):
        if not summary_input.strip():
            st.warning("Please enter research text.")
        elif summarize_text is None:
            show_missing_module("utils/summarizer.py")
        else:
            with st.spinner("Generating summary..."):
                try:
                    summary_output = call_summarizer(
                        summary_input,
                        summary_style,
                    )
                    st.session_state["summary_output"] = summary_output
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")

    if st.session_state.get("summary_output"):
        st.text_area(
            "Generated summary",
            value=st.session_state["summary_output"],
            height=260,
            key="summary_result",
        )

        st.download_button(
            "Download Summary",
            data=st.session_state["summary_output"],
            file_name="research_summary.txt",
            mime="text/plain",
            key="download_summary",
        )


# ---------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------

with tabs[1]:
    st.subheader("Keyword Extraction")

    keyword_count = st.slider(
        "Number of keywords",
        min_value=5,
        max_value=30,
        value=12,
        key="keyword_count",
    )

    keyword_input = st.text_area(
        "Research text",
        height=280,
        placeholder="Paste research content to identify important keywords.",
        key="keyword_input",
    )

    if st.button(
        "Extract Keywords",
        type="primary",
        key="extract_keywords_button",
    ):
        if not keyword_input.strip():
            st.warning("Please enter research text.")
        elif extract_keywords is None:
            show_missing_module("utils/keyword_extractor.py")
        else:
            with st.spinner("Extracting keywords..."):
                try:
                    keyword_output = call_keyword_extractor(
                        keyword_input,
                        keyword_count,
                    )
                    st.session_state["keyword_output"] = keyword_output
                except Exception as exc:
                    st.error(f"Keyword extraction failed: {exc}")

    if st.session_state.get("keyword_output"):
        st.text_area(
            "Extracted keywords",
            value=st.session_state["keyword_output"],
            height=240,
            key="keyword_result",
        )

        st.download_button(
            "Download Keywords",
            data=st.session_state["keyword_output"],
            file_name="research_keywords.txt",
            mime="text/plain",
            key="download_keywords",
        )


# ---------------------------------------------------------
# Literature review
# ---------------------------------------------------------

with tabs[2]:
    st.subheader("Literature Review Generator")

    literature_input = st.text_area(
        "Paper content or combined research notes",
        height=330,
        placeholder=(
            "Paste one or more paper summaries, abstracts, methodologies, "
            "findings, and conclusions."
        ),
        key="literature_input",
    )

    if st.button(
        "Generate Literature Review",
        type="primary",
        key="generate_literature",
    ):
        if not literature_input.strip():
            st.warning("Please enter research content.")
        elif generate_literature_review is None:
            show_missing_module("utils/literature_review_generator.py")
        else:
            with st.spinner("Generating literature review..."):
                try:
                    literature_output = call_literature_review(
                        literature_input
                    )
                    st.session_state["literature_output"] = literature_output
                except Exception as exc:
                    st.error(f"Literature review generation failed: {exc}")

    if st.session_state.get("literature_output"):
        st.text_area(
            "Generated literature review",
            value=st.session_state["literature_output"],
            height=320,
            key="literature_result",
        )

        st.download_button(
            "Download Literature Review",
            data=st.session_state["literature_output"],
            file_name="literature_review.txt",
            mime="text/plain",
            key="download_literature",
        )


# ---------------------------------------------------------
# Paper comparison
# ---------------------------------------------------------

with tabs[3]:
    st.subheader("Research Paper Comparison")

    comparison_col1, comparison_col2 = st.columns(2)

    with comparison_col1:
        paper_one = st.text_area(
            "Paper 1",
            height=300,
            placeholder="Paste the first paper or its summary.",
            key="paper_one",
        )

    with comparison_col2:
        paper_two = st.text_area(
            "Paper 2",
            height=300,
            placeholder="Paste the second paper or its summary.",
            key="paper_two",
        )

    if st.button(
        "Compare Papers",
        type="primary",
        key="compare_papers_button",
    ):
        if not paper_one.strip() or not paper_two.strip():
            st.warning("Please enter both papers.")
        elif compare_papers is None:
            show_missing_module("utils/research_paper_comparison.py")
        else:
            with st.spinner("Comparing papers..."):
                try:
                    comparison_output = call_comparison(
                        paper_one,
                        paper_two,
                    )
                    st.session_state["comparison_output"] = comparison_output
                except Exception as exc:
                    st.error(f"Paper comparison failed: {exc}")

    if st.session_state.get("comparison_output"):
        st.text_area(
            "Comparison result",
            value=st.session_state["comparison_output"],
            height=320,
            key="comparison_result",
        )

        st.download_button(
            "Download Comparison",
            data=st.session_state["comparison_output"],
            file_name="paper_comparison.txt",
            mime="text/plain",
            key="download_comparison",
        )


# ---------------------------------------------------------
# Citation generator
# ---------------------------------------------------------

with tabs[4]:
    st.subheader("Citation Generator")

    citation_col1, citation_col2 = st.columns(2)

    with citation_col1:
        citation_title = st.text_input(
            "Paper title",
            key="citation_title",
        )
        citation_authors = st.text_input(
            "Authors",
            placeholder="Example: John Smith, Mary Thomas",
            key="citation_authors",
        )
        citation_year = st.text_input(
            "Publication year",
            key="citation_year",
        )
        citation_source = st.text_input(
            "Journal, conference, or publisher",
            key="citation_source",
        )

    with citation_col2:
        citation_style = st.selectbox(
            "Citation style",
            [
                "APA",
                "IEEE",
                "MLA",
                "Chicago",
                "Harvard",
                "BibTeX",
            ],
            key="citation_style",
        )
        citation_doi = st.text_input(
            "DOI (optional)",
            key="citation_doi",
        )
        citation_url = st.text_input(
            "URL (optional)",
            key="citation_url",
        )

    if st.button(
        "Generate Citation",
        type="primary",
        key="generate_citation_button",
    ):
        if not citation_title.strip():
            st.warning("Please enter the paper title.")
        elif generate_citation is None:
            show_missing_module("utils/citation_generator.py")
        else:
            with st.spinner("Generating citation..."):
                try:
                    citation_output = call_citation_generator(
                        title=citation_title,
                        authors=citation_authors,
                        year=citation_year,
                        source=citation_source,
                        style=citation_style,
                        doi=citation_doi,
                        url=citation_url,
                    )
                    st.session_state["citation_output"] = citation_output
                except Exception as exc:
                    st.error(f"Citation generation failed: {exc}")

    if st.session_state.get("citation_output"):
        st.code(
            st.session_state["citation_output"],
            language=None,
        )

        st.download_button(
            "Download Citation",
            data=st.session_state["citation_output"],
            file_name="citation.txt",
            mime="text/plain",
            key="download_citation",
        )


# ---------------------------------------------------------
# Translator
# ---------------------------------------------------------

with tabs[5]:
    st.subheader("Multi-Language Translator")

    translation_languages = {
        "Automatic Detection": "auto",
        "English": "en",
        "Hindi": "hi",
        "Malayalam": "ml",
        "Tamil": "ta",
        "Telugu": "te",
        "Kannada": "kn",
        "Arabic": "ar",
        "French": "fr",
        "German": "de",
        "Spanish": "es",
    }

    translate_col1, translate_col2, translate_col3 = st.columns(3)

    with translate_col1:
        source_name = st.selectbox(
            "Source language",
            list(translation_languages.keys()),
            index=0,
            key="source_language",
        )

    with translate_col2:
        target_names = [
            name
            for name in translation_languages
            if name != "Automatic Detection"
        ]
        target_name = st.selectbox(
            "Target language",
            target_names,
            index=target_names.index("Malayalam"),
            key="target_language",
        )

    with translate_col3:
        translation_engine = st.selectbox(
            "Engine",
            ["auto", "marian", "google"],
            key="translation_engine",
        )

    translation_input = st.text_area(
        "Text to translate",
        height=280,
        key="translation_input",
    )

    if st.button(
        "Translate Text",
        type="primary",
        key="translate_button",
    ):
        if not translation_input.strip():
            st.warning("Please enter text to translate.")
        elif translate_text is None and translate_text_only is None:
            show_missing_module("utils/translator.py")
        else:
            with st.spinner("Translating..."):
                try:
                    translation_output = call_translation(
                        text=translation_input,
                        source_language=translation_languages[source_name],
                        target_language=translation_languages[target_name],
                        engine=translation_engine,
                    )
                    st.session_state["translation_output"] = translation_output
                except Exception as exc:
                    st.error(f"Translation failed: {exc}")

    if st.session_state.get("translation_output"):
        st.text_area(
            "Translated text",
            value=st.session_state["translation_output"],
            height=260,
            key="translation_result",
        )

        st.download_button(
            "Download Translation",
            data=st.session_state["translation_output"],
            file_name="translated_text.txt",
            mime="text/plain",
            key="download_translation",
        )


# ---------------------------------------------------------
# Text-to-speech
# ---------------------------------------------------------

with tabs[6]:
    st.subheader("Text-to-Speech")

    voice_languages = {
        "English": "en",
        "Hindi": "hi",
        "Malayalam": "ml",
        "Tamil": "ta",
        "Telugu": "te",
        "Kannada": "kn",
        "Arabic": "ar",
        "French": "fr",
        "German": "de",
        "Spanish": "es",
    }

    voice_col1, voice_col2 = st.columns(2)

    with voice_col1:
        voice_language_name = st.selectbox(
            "Audio language",
            list(voice_languages.keys()),
            key="voice_language",
        )

    with voice_col2:
        voice_engine = st.selectbox(
            "Speech engine",
            ["auto", "gtts", "pyttsx3"],
            key="voice_engine",
        )

    voice_input = st.text_area(
        "Text to convert into audio",
        height=280,
        placeholder="Paste a summary, translation, answer, or research note.",
        key="voice_input",
    )

    if st.button(
        "Generate Audio",
        type="primary",
        key="generate_audio_button",
    ):
        if not voice_input.strip():
            st.warning("Please enter text.")
        elif text_to_speech is None:
            show_missing_module("utils/voice.py")
        else:
            with st.spinner("Generating audio..."):
                try:
                    audio_data, audio_name, audio_mime = create_audio(
                        text=voice_input,
                        language=voice_languages[voice_language_name],
                        engine=voice_engine,
                    )

                    st.session_state["voice_audio_data"] = audio_data
                    st.session_state["voice_audio_name"] = audio_name
                    st.session_state["voice_audio_mime"] = audio_mime

                except Exception as exc:
                    st.error(f"Audio generation failed: {exc}")

    if st.session_state.get("voice_audio_data"):
        st.audio(
            st.session_state["voice_audio_data"],
            format=st.session_state["voice_audio_mime"],
        )

        st.download_button(
            "Download Audio",
            data=st.session_state["voice_audio_data"],
            file_name=st.session_state["voice_audio_name"],
            mime=st.session_state["voice_audio_mime"],
            key="download_audio",
        )


# ---------------------------------------------------------
# Report export
# ---------------------------------------------------------

with tabs[7]:
    st.subheader("PDF and DOCX Report Export")

    report_title = st.text_input(
        "Report title",
        value="AI Research Report",
        key="report_title",
    )

    report_sections = {
        "Summary": st.text_area(
            "Summary",
            value=st.session_state.get("summary_output", ""),
            height=140,
            key="report_summary",
        ),
        "Keywords": st.text_area(
            "Keywords",
            value=st.session_state.get("keyword_output", ""),
            height=120,
            key="report_keywords",
        ),
        "Literature Review": st.text_area(
            "Literature Review",
            value=st.session_state.get("literature_output", ""),
            height=160,
            key="report_literature",
        ),
        "Comparison": st.text_area(
            "Paper Comparison",
            value=st.session_state.get("comparison_output", ""),
            height=140,
            key="report_comparison",
        ),
        "Citation": st.text_area(
            "Citation",
            value=st.session_state.get("citation_output", ""),
            height=100,
            key="report_citation",
        ),
    }

    report_format = st.radio(
        "Export format",
        ["PDF", "DOCX"],
        horizontal=True,
        key="report_format",
    )

    if st.button(
        "Generate Report",
        type="primary",
        key="generate_report_button",
    ):
        non_empty_sections = {
            heading: content
            for heading, content in report_sections.items()
            if content.strip()
        }

        if not report_title.strip():
            st.warning("Please enter a report title.")
        elif not non_empty_sections:
            st.warning("Please enter content in at least one report section.")
        else:
            with st.spinner("Generating report..."):
                try:
                    safe_name = "".join(
                        character
                        for character in report_title
                        if character.isalnum() or character in (" ", "_", "-")
                    ).strip().replace(" ", "_")

                    if report_format == "PDF":
                        if generate_pdf_report is None:
                            raise RuntimeError(
                                "PDF report generator is unavailable."
                            )

                        output_path = EXPORT_DIR / f"{safe_name or 'report'}.pdf"

                        generated_path = generate_pdf_report(
                            title=report_title,
                            sections=non_empty_sections,
                            output_path=str(output_path),
                        )

                        mime = "application/pdf"

                    else:
                        if generate_docx_report is None:
                            raise RuntimeError(
                                "DOCX report generator is unavailable."
                            )

                        output_path = EXPORT_DIR / f"{safe_name or 'report'}.docx"

                        generated_path = generate_docx_report(
                            title=report_title,
                            sections=non_empty_sections,
                            output_path=str(output_path),
                        )

                        mime = (
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document"
                        )

                    report_path = Path(generated_path)

                    st.session_state["generated_report_data"] = (
                        report_path.read_bytes()
                    )
                    st.session_state["generated_report_name"] = report_path.name
                    st.session_state["generated_report_mime"] = mime

                    st.success("Report generated successfully.")

                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")

    if st.session_state.get("generated_report_data"):
        st.download_button(
            "Download Generated Report",
            data=st.session_state["generated_report_data"],
            file_name=st.session_state["generated_report_name"],
            mime=st.session_state["generated_report_mime"],
            key="download_generated_report",
        )


# ---------------------------------------------------------
# Footer navigation
# ---------------------------------------------------------

st.divider()

navigation_col1, navigation_col2, navigation_col3 = st.columns(3)

with navigation_col1:
    if st.button(
        "📤 Upload Documents",
        use_container_width=True,
        key="tools_to_upload",
    ):
        st.switch_page("pages/02_Upload_Documents.py")

with navigation_col2:
    if st.button(
        "💬 Research Chat",
        use_container_width=True,
        key="tools_to_chat",
    ):
        st.switch_page("pages/03_Research_Chat.py")

with navigation_col3:
    if st.button(
        "📊 Analytics Dashboard",
        use_container_width=True,
        key="tools_to_dashboard",
    ):
        st.switch_page("pages/05_Analytics_Dashboard.py")
