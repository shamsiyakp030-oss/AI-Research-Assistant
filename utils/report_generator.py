"""
utils/report_generator.py

Simple PDF/DOCX report generator for AI Research Assistant.
Requires:
    pip install reportlab python-docx
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

from docx import Document
from docx.shared import Pt
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet


def generate_pdf_report(
    title: str,
    sections: Dict[str, str],
    output_path: str = "report.pdf",
) -> str:
    """Generate a simple PDF report."""
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(output_path)
    story = [Paragraph(f"<b>{title}</b>", styles["Title"])]

    for heading, content in sections.items():
        story.append(Paragraph(f"<b>{heading}</b>", styles["Heading2"]))
        story.append(Paragraph(content.replace("\n", "<br/>"), styles["BodyText"]))

    doc.build(story)
    return str(Path(output_path).resolve())


def generate_docx_report(
    title: str,
    sections: Dict[str, str],
    output_path: str = "report.docx",
) -> str:
    """Generate a simple DOCX report."""
    doc = Document()
    doc.add_heading(title, level=1)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for heading, content in sections.items():
        doc.add_heading(heading, level=2)
        doc.add_paragraph(content)

    doc.save(output_path)
    return str(Path(output_path).resolve())


def generate_report(
    title: str,
    sections: Dict[str, str],
    output_path: str,
) -> str:
    """
    Automatically generate PDF or DOCX based on extension.
    """
    suffix = Path(output_path).suffix.lower()

    if suffix == ".pdf":
        return generate_pdf_report(title, sections, output_path)

    if suffix == ".docx":
        return generate_docx_report(title, sections, output_path)

    raise ValueError("Output file must end with .pdf or .docx")


__all__ = [
    "generate_pdf_report",
    "generate_docx_report",
    "generate_report",
]
