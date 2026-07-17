"""
utils/citation_generator.py
===========================

Intermediate-level citation generator for an AI Research Assistant.

Supported styles
----------------
- APA 7th
- IEEE
- MLA 9th
- Chicago Author-Date
- Harvard
- BibTeX

Features
--------
- Generate citations from metadata dictionaries
- Support journal articles, conference papers, books, websites, and theses
- Author-name normalization
- DOI and URL cleanup
- In-text citation generation
- Reference-list generation
- BibTeX export
- Streamlit-ready helper
- Graceful validation and fallback values

Example
-------
from utils.citation_generator import generate_citation

metadata = {
    "title": "Deep Learning for Medical Imaging",
    "authors": ["Asha Nair", "Rahul Kumar"],
    "year": 2025,
    "journal": "Journal of AI Research",
    "volume": "12",
    "issue": "3",
    "pages": "100-115",
    "doi": "10.1234/example.2025.001",
}

citation = generate_citation(metadata, style="apa")
print(citation)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Sequence


# ============================================================
# Enums and data classes
# ============================================================

class CitationStyle(str, Enum):
    APA = "apa"
    IEEE = "ieee"
    MLA = "mla"
    CHICAGO = "chicago"
    HARVARD = "harvard"
    BIBTEX = "bibtex"


class SourceType(str, Enum):
    JOURNAL_ARTICLE = "journal_article"
    CONFERENCE_PAPER = "conference_paper"
    BOOK = "book"
    BOOK_CHAPTER = "book_chapter"
    WEBSITE = "website"
    THESIS = "thesis"
    REPORT = "report"
    GENERIC = "generic"


@dataclass
class CitationMetadata:
    title: str
    authors: list[str] = field(default_factory=list)
    year: Optional[int | str] = None
    month: Optional[str] = None
    day: Optional[int | str] = None

    source_type: SourceType | str = SourceType.JOURNAL_ARTICLE

    journal: Optional[str] = None
    conference: Optional[str] = None
    book_title: Optional[str] = None
    publisher: Optional[str] = None
    institution: Optional[str] = None

    volume: Optional[str] = None
    issue: Optional[str] = None
    pages: Optional[str] = None
    edition: Optional[str] = None

    doi: Optional[str] = None
    url: Optional[str] = None
    access_date: Optional[str] = None

    city: Optional[str] = None
    editors: list[str] = field(default_factory=list)
    report_number: Optional[str] = None
    thesis_type: Optional[str] = None

    abstract: Optional[str] = None
    keywords: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.title = clean_text(self.title)

        if not self.title:
            raise ValueError("Citation title cannot be empty.")

        self.authors = normalize_author_list(self.authors)
        self.editors = normalize_author_list(self.editors)
        self.source_type = normalize_source_type(self.source_type)

        if self.year is not None:
            year_text = str(self.year).strip()
            if year_text and not re.fullmatch(r"\d{4}|n\.d\.", year_text, flags=re.I):
                raise ValueError("Year must be a four-digit year or 'n.d.'.")

        if self.doi:
            self.doi = normalize_doi(self.doi)

        if self.url:
            self.url = normalize_url(self.url)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_type"] = self.source_type.value
        return data


# ============================================================
# General helpers
# ============================================================

def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_style(style: CitationStyle | str) -> CitationStyle:
    if isinstance(style, CitationStyle):
        return style

    value = clean_text(style).lower().replace("-", "_").replace(" ", "_")

    aliases = {
        "apa": CitationStyle.APA,
        "apa7": CitationStyle.APA,
        "apa_7": CitationStyle.APA,
        "ieee": CitationStyle.IEEE,
        "mla": CitationStyle.MLA,
        "mla9": CitationStyle.MLA,
        "chicago": CitationStyle.CHICAGO,
        "chicago_author_date": CitationStyle.CHICAGO,
        "harvard": CitationStyle.HARVARD,
        "bibtex": CitationStyle.BIBTEX,
        "bib": CitationStyle.BIBTEX,
    }

    if value not in aliases:
        raise ValueError(f"Unsupported citation style: {style}")

    return aliases[value]


def normalize_source_type(source_type: SourceType | str) -> SourceType:
    if isinstance(source_type, SourceType):
        return source_type

    value = clean_text(source_type).lower().replace("-", "_").replace(" ", "_")

    aliases = {
        "journal": SourceType.JOURNAL_ARTICLE,
        "journal_article": SourceType.JOURNAL_ARTICLE,
        "article": SourceType.JOURNAL_ARTICLE,
        "conference": SourceType.CONFERENCE_PAPER,
        "conference_paper": SourceType.CONFERENCE_PAPER,
        "proceedings": SourceType.CONFERENCE_PAPER,
        "book": SourceType.BOOK,
        "book_chapter": SourceType.BOOK_CHAPTER,
        "chapter": SourceType.BOOK_CHAPTER,
        "website": SourceType.WEBSITE,
        "web": SourceType.WEBSITE,
        "thesis": SourceType.THESIS,
        "dissertation": SourceType.THESIS,
        "report": SourceType.REPORT,
        "generic": SourceType.GENERIC,
    }

    return aliases.get(value, SourceType.GENERIC)


def normalize_doi(doi: str) -> str:
    value = clean_text(doi)
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.I)
    value = re.sub(r"^doi:\s*", "", value, flags=re.I)
    return value.strip()


def normalize_url(url: str) -> str:
    value = clean_text(url)
    if not value:
        return ""
    if not re.match(r"^https?://", value, flags=re.I):
        value = "https://" + value
    return value


def title_case_preserve_acronyms(title: str) -> str:
    words = clean_text(title).split()
    converted = []

    for word in words:
        if word.isupper() and len(word) <= 6:
            converted.append(word)
        else:
            converted.append(word.capitalize())

    return " ".join(converted)


def sentence_case_title(title: str) -> str:
    value = clean_text(title)
    if not value:
        return ""

    first = value[0].upper() + value[1:]
    return first


def strip_terminal_punctuation(text: str) -> str:
    return clean_text(text).rstrip(".,;:")


def ensure_period(text: str) -> str:
    value = clean_text(text)
    if not value:
        return ""
    return value if value.endswith(".") else value + "."


# ============================================================
# Author formatting
# ============================================================

def normalize_author_list(authors: Any) -> list[str]:
    if authors is None:
        return []

    if isinstance(authors, str):
        if ";" in authors:
            items = authors.split(";")
        elif " and " in authors.lower():
            items = re.split(r"\s+and\s+", authors, flags=re.I)
        elif "," in authors and len(authors.split(",")) > 2:
            items = [authors]
        else:
            items = [authors]
    elif isinstance(authors, Iterable):
        items = list(authors)
    else:
        items = [str(authors)]

    return [clean_text(item) for item in items if clean_text(item)]


def split_person_name(name: str) -> tuple[str, str, list[str]]:
    """
    Returns: surname, given_name, middle_names
    """
    value = clean_text(name)

    if not value:
        return "", "", []

    if "," in value:
        surname, remainder = value.split(",", 1)
        parts = clean_text(remainder).split()
        given = parts[0] if parts else ""
        middle = parts[1:] if len(parts) > 1 else []
        return clean_text(surname), given, middle

    parts = value.split()

    if len(parts) == 1:
        return parts[0], "", []

    surname = parts[-1]
    given = parts[0]
    middle = parts[1:-1]

    return surname, given, middle


def initials_from_names(given: str, middle: Sequence[str] = ()) -> str:
    initials = []

    for item in [given, *middle]:
        item = clean_text(item)
        if item:
            initials.append(item[0].upper() + ".")

    return " ".join(initials)


def format_author_apa(name: str) -> str:
    surname, given, middle = split_person_name(name)
    initials = initials_from_names(given, middle)

    if initials:
        return f"{surname}, {initials}"
    return surname


def format_authors_apa(authors: Sequence[str]) -> str:
    if not authors:
        return ""

    formatted = [format_author_apa(author) for author in authors]

    if len(formatted) == 1:
        return formatted[0]

    if len(formatted) <= 20:
        return ", ".join(formatted[:-1]) + ", & " + formatted[-1]

    return ", ".join(formatted[:19]) + ", ... " + formatted[-1]


def format_author_ieee(name: str) -> str:
    surname, given, middle = split_person_name(name)
    initials = initials_from_names(given, middle)

    if initials:
        return f"{initials} {surname}"
    return surname


def format_authors_ieee(authors: Sequence[str]) -> str:
    if not authors:
        return ""

    formatted = [format_author_ieee(author) for author in authors]

    if len(formatted) == 1:
        return formatted[0]

    return ", ".join(formatted[:-1]) + ", and " + formatted[-1]


def format_author_mla(name: str, invert: bool = False) -> str:
    surname, given, middle = split_person_name(name)
    rest = " ".join([given, *middle]).strip()

    if invert:
        return f"{surname}, {rest}".strip(", ")

    return " ".join([rest, surname]).strip()


def format_authors_mla(authors: Sequence[str]) -> str:
    if not authors:
        return ""

    if len(authors) == 1:
        return format_author_mla(authors[0], invert=True)

    if len(authors) == 2:
        first = format_author_mla(authors[0], invert=True)
        second = format_author_mla(authors[1], invert=False)
        return f"{first}, and {second}"

    first = format_author_mla(authors[0], invert=True)
    return f"{first}, et al."


def format_author_harvard(name: str) -> str:
    surname, given, middle = split_person_name(name)
    initials = initials_from_names(given, middle).replace(" ", "")
    return f"{surname}, {initials}" if initials else surname


def format_authors_harvard(authors: Sequence[str]) -> str:
    if not authors:
        return ""

    formatted = [format_author_harvard(author) for author in authors]

    if len(formatted) == 1:
        return formatted[0]

    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"

    return ", ".join(formatted[:-1]) + " and " + formatted[-1]


def author_surname(name: str) -> str:
    surname, _, _ = split_person_name(name)
    return surname


# ============================================================
# Metadata conversion
# ============================================================

def metadata_from_mapping(data: Mapping[str, Any]) -> CitationMetadata:
    authors = (
        data.get("authors")
        or data.get("author")
        or data.get("creators")
        or []
    )

    editors = data.get("editors") or data.get("editor") or []

    metadata = CitationMetadata(
        title=data.get("title") or data.get("paper_title") or "Untitled work",
        authors=normalize_author_list(authors),
        year=data.get("year") or data.get("publication_year"),
        month=data.get("month"),
        day=data.get("day"),
        source_type=data.get("source_type") or data.get("type") or "journal_article",
        journal=data.get("journal") or data.get("journal_name"),
        conference=data.get("conference") or data.get("conference_name"),
        book_title=data.get("book_title"),
        publisher=data.get("publisher"),
        institution=data.get("institution") or data.get("university"),
        volume=data.get("volume"),
        issue=data.get("issue") or data.get("number"),
        pages=data.get("pages") or data.get("page_range"),
        edition=data.get("edition"),
        doi=data.get("doi"),
        url=data.get("url") or data.get("link"),
        access_date=data.get("access_date"),
        city=data.get("city") or data.get("location"),
        editors=normalize_author_list(editors),
        report_number=data.get("report_number"),
        thesis_type=data.get("thesis_type") or data.get("degree"),
        abstract=data.get("abstract"),
        keywords=list(data.get("keywords") or []),
    )

    metadata.validate()
    return metadata


def ensure_metadata(
    metadata: CitationMetadata | Mapping[str, Any],
) -> CitationMetadata:
    if isinstance(metadata, CitationMetadata):
        metadata.validate()
        return metadata

    if isinstance(metadata, Mapping):
        return metadata_from_mapping(metadata)

    raise TypeError("Metadata must be CitationMetadata or a mapping.")


# ============================================================
# Citation generators
# ============================================================

def apa_citation(metadata: CitationMetadata) -> str:
    authors = format_authors_apa(metadata.authors)
    year = str(metadata.year or "n.d.")
    title = sentence_case_title(metadata.title)

    prefix = f"{authors} " if authors else ""
    prefix += f"({year}). "

    source_type = metadata.source_type

    if source_type == SourceType.JOURNAL_ARTICLE:
        citation = prefix + ensure_period(title)

        if metadata.journal:
            citation += f" {metadata.journal}"

        volume_issue = ""
        if metadata.volume:
            volume_issue += str(metadata.volume)
        if metadata.issue:
            volume_issue += f"({metadata.issue})"

        if volume_issue:
            citation += f", {volume_issue}"

        if metadata.pages:
            citation += f", {metadata.pages}"

        citation = ensure_period(citation)

    elif source_type == SourceType.CONFERENCE_PAPER:
        citation = prefix + ensure_period(title)

        if metadata.conference:
            citation += f" In {metadata.conference}"

        if metadata.pages:
            citation += f" (pp. {metadata.pages})"

        if metadata.publisher:
            citation += f". {metadata.publisher}"

        citation = ensure_period(citation)

    elif source_type == SourceType.BOOK:
        citation = prefix + sentence_case_title(title)

        if metadata.edition:
            citation += f" ({metadata.edition} ed.)"

        citation = ensure_period(citation)

        if metadata.publisher:
            citation += f" {metadata.publisher}."

    elif source_type == SourceType.BOOK_CHAPTER:
        citation = prefix + ensure_period(title)

        if metadata.editors:
            editors = format_authors_apa(metadata.editors)
            citation += f" In {editors} (Eds.),"

        if metadata.book_title:
            citation += f" {metadata.book_title}"

        if metadata.pages:
            citation += f" (pp. {metadata.pages})"

        if metadata.publisher:
            citation += f". {metadata.publisher}"

        citation = ensure_period(citation)

    elif source_type == SourceType.WEBSITE:
        citation = prefix + ensure_period(title)

        if metadata.publisher:
            citation += f" {metadata.publisher}."

    elif source_type == SourceType.THESIS:
        citation = prefix + ensure_period(title)
        thesis_type = metadata.thesis_type or "Thesis"

        if metadata.institution:
            citation += f" [{thesis_type}, {metadata.institution}]."
        else:
            citation += f" [{thesis_type}]."

    elif source_type == SourceType.REPORT:
        citation = prefix + title

        if metadata.report_number:
            citation += f" (Report No. {metadata.report_number})"

        citation = ensure_period(citation)

        if metadata.institution:
            citation += f" {metadata.institution}."

    else:
        citation = prefix + ensure_period(title)

    if metadata.doi:
        citation += f" https://doi.org/{metadata.doi}"
    elif metadata.url:
        citation += f" {metadata.url}"

    return clean_text(citation)


def ieee_citation(metadata: CitationMetadata, number: Optional[int] = None) -> str:
    authors = format_authors_ieee(metadata.authors)
    title = strip_terminal_punctuation(metadata.title)
    prefix = f"[{number}] " if number is not None else ""

    if authors:
        citation = f'{prefix}{authors}, "{title},"'
    else:
        citation = f'{prefix}"{title},"'

    source_type = metadata.source_type

    if source_type == SourceType.JOURNAL_ARTICLE:
        if metadata.journal:
            citation += f" {metadata.journal}"

        if metadata.volume:
            citation += f", vol. {metadata.volume}"

        if metadata.issue:
            citation += f", no. {metadata.issue}"

        if metadata.pages:
            citation += f", pp. {metadata.pages}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    elif source_type == SourceType.CONFERENCE_PAPER:
        if metadata.conference:
            citation += f" in {metadata.conference}"

        if metadata.pages:
            citation += f", pp. {metadata.pages}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    elif source_type == SourceType.BOOK:
        if metadata.city:
            citation += f" {metadata.city}:"

        if metadata.publisher:
            citation += f" {metadata.publisher},"

        if metadata.year:
            citation += f" {metadata.year}"

        citation += "."

    elif source_type == SourceType.WEBSITE:
        if metadata.publisher:
            citation += f" {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        if metadata.url:
            citation += f". [Online]. Available: {metadata.url}"

        if metadata.access_date:
            citation += f". Accessed: {metadata.access_date}"

        citation += "."

    elif source_type == SourceType.THESIS:
        thesis_type = metadata.thesis_type or "thesis"
        citation += f" {thesis_type}"

        if metadata.institution:
            citation += f", {metadata.institution}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    else:
        if metadata.publisher:
            citation += f" {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    if metadata.doi:
        citation += f" doi: {metadata.doi}."

    return clean_text(citation)


def mla_citation(metadata: CitationMetadata) -> str:
    authors = format_authors_mla(metadata.authors)
    title = strip_terminal_punctuation(metadata.title)

    citation = f"{authors}. " if authors else ""
    citation += f'"{title}."'

    source_type = metadata.source_type

    if source_type == SourceType.JOURNAL_ARTICLE:
        if metadata.journal:
            citation += f" {metadata.journal}"

        if metadata.volume:
            citation += f", vol. {metadata.volume}"

        if metadata.issue:
            citation += f", no. {metadata.issue}"

        if metadata.year:
            citation += f", {metadata.year}"

        if metadata.pages:
            citation += f", pp. {metadata.pages}"

        citation += "."

    elif source_type == SourceType.CONFERENCE_PAPER:
        if metadata.conference:
            citation += f" {metadata.conference}"

        if metadata.publisher:
            citation += f", {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        if metadata.pages:
            citation += f", pp. {metadata.pages}"

        citation += "."

    elif source_type == SourceType.BOOK:
        citation = f"{authors}. " if authors else ""
        citation += title_case_preserve_acronyms(metadata.title)

        if metadata.edition:
            citation += f", {metadata.edition} ed."

        if metadata.publisher:
            citation += f", {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    elif source_type == SourceType.WEBSITE:
        if metadata.publisher:
            citation += f" {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        if metadata.url:
            citation += f", {metadata.url}"

        if metadata.access_date:
            citation += f". Accessed {metadata.access_date}"

        citation += "."

    else:
        if metadata.publisher:
            citation += f" {metadata.publisher}"

        if metadata.year:
            citation += f", {metadata.year}"

        citation += "."

    if metadata.doi:
        citation += f" https://doi.org/{metadata.doi}."

    return clean_text(citation)


def chicago_citation(metadata: CitationMetadata) -> str:
    authors = format_authors_harvard(metadata.authors)
    year = str(metadata.year or "n.d.")
    title = strip_terminal_punctuation(metadata.title)

    citation = f"{authors}. " if authors else ""
    citation += f'{year}. "{title}."'

    if metadata.journal:
        citation += f" {metadata.journal}"

    if metadata.volume:
        citation += f" {metadata.volume}"

    if metadata.issue:
        citation += f", no. {metadata.issue}"

    if metadata.pages:
        citation += f": {metadata.pages}"

    citation += "."

    if metadata.publisher and metadata.source_type != SourceType.JOURNAL_ARTICLE:
        citation += f" {metadata.publisher}."

    if metadata.doi:
        citation += f" https://doi.org/{metadata.doi}."
    elif metadata.url:
        citation += f" {metadata.url}."

    return clean_text(citation)


def harvard_citation(metadata: CitationMetadata) -> str:
    authors = format_authors_harvard(metadata.authors)
    year = str(metadata.year or "n.d.")
    title = strip_terminal_punctuation(metadata.title)

    citation = f"{authors} " if authors else ""
    citation += f"({year}) '{title}'"

    if metadata.journal:
        citation += f", {metadata.journal}"

    if metadata.volume:
        citation += f", {metadata.volume}"

    if metadata.issue:
        citation += f"({metadata.issue})"

    if metadata.pages:
        citation += f", pp. {metadata.pages}"

    citation += "."

    if metadata.publisher and metadata.source_type != SourceType.JOURNAL_ARTICLE:
        citation += f" {metadata.publisher}."

    if metadata.doi:
        citation += f" doi: {metadata.doi}."
    elif metadata.url:
        citation += f" Available at: {metadata.url}"

        if metadata.access_date:
            citation += f" (Accessed: {metadata.access_date})"

        citation += "."

    return clean_text(citation)


# ============================================================
# BibTeX
# ============================================================

def bibtex_escape(value: Any) -> str:
    text = clean_text(value)
    text = text.replace("{", r"\{").replace("}", r"\}")
    return text


def bibtex_key(metadata: CitationMetadata) -> str:
    first_author = author_surname(metadata.authors[0]) if metadata.authors else "anonymous"
    year = str(metadata.year or "nd")
    title_words = re.findall(r"[A-Za-z0-9]+", metadata.title)

    title_part = title_words[0].lower() if title_words else "work"
    key = f"{first_author.lower()}{year}{title_part}"
    return re.sub(r"[^a-zA-Z0-9_-]", "", key)


def bibtex_entry_type(source_type: SourceType) -> str:
    mapping = {
        SourceType.JOURNAL_ARTICLE: "article",
        SourceType.CONFERENCE_PAPER: "inproceedings",
        SourceType.BOOK: "book",
        SourceType.BOOK_CHAPTER: "incollection",
        SourceType.THESIS: "phdthesis",
        SourceType.REPORT: "techreport",
        SourceType.WEBSITE: "misc",
        SourceType.GENERIC: "misc",
    }

    return mapping[source_type]


def bibtex_citation(metadata: CitationMetadata) -> str:
    entry_type = bibtex_entry_type(metadata.source_type)
    key = bibtex_key(metadata)

    fields: list[tuple[str, str]] = []

    if metadata.authors:
        fields.append(("author", " and ".join(metadata.authors)))

    fields.append(("title", metadata.title))

    if metadata.year:
        fields.append(("year", str(metadata.year)))

    if metadata.journal:
        fields.append(("journal", metadata.journal))

    if metadata.conference:
        fields.append(("booktitle", metadata.conference))

    if metadata.book_title:
        fields.append(("booktitle", metadata.book_title))

    if metadata.publisher:
        fields.append(("publisher", metadata.publisher))

    if metadata.institution:
        institution_field = (
            "school"
            if metadata.source_type == SourceType.THESIS
            else "institution"
        )
        fields.append((institution_field, metadata.institution))

    if metadata.volume:
        fields.append(("volume", metadata.volume))

    if metadata.issue:
        fields.append(("number", metadata.issue))

    if metadata.pages:
        fields.append(("pages", metadata.pages.replace("-", "--")))

    if metadata.edition:
        fields.append(("edition", metadata.edition))

    if metadata.doi:
        fields.append(("doi", metadata.doi))

    if metadata.url:
        fields.append(("url", metadata.url))

    if metadata.report_number:
        fields.append(("number", metadata.report_number))

    if metadata.abstract:
        fields.append(("abstract", metadata.abstract))

    if metadata.keywords:
        fields.append(("keywords", ", ".join(metadata.keywords)))

    lines = [f"@{entry_type}{{{key},"]

    for index, (field_name, value) in enumerate(fields):
        comma = "," if index < len(fields) - 1 else ""
        lines.append(
            f"  {field_name} = {{{bibtex_escape(value)}}}{comma}"
        )

    lines.append("}")

    return "\n".join(lines)


# ============================================================
# Public citation API
# ============================================================

def generate_citation(
    metadata: CitationMetadata | Mapping[str, Any],
    style: CitationStyle | str = CitationStyle.APA,
    number: Optional[int] = None,
) -> str:
    item = ensure_metadata(metadata)
    citation_style = normalize_style(style)

    if citation_style == CitationStyle.APA:
        return apa_citation(item)

    if citation_style == CitationStyle.IEEE:
        return ieee_citation(item, number=number)

    if citation_style == CitationStyle.MLA:
        return mla_citation(item)

    if citation_style == CitationStyle.CHICAGO:
        return chicago_citation(item)

    if citation_style == CitationStyle.HARVARD:
        return harvard_citation(item)

    if citation_style == CitationStyle.BIBTEX:
        return bibtex_citation(item)

    raise ValueError(f"Unsupported citation style: {style}")


def generate_reference_list(
    records: Sequence[CitationMetadata | Mapping[str, Any]],
    style: CitationStyle | str = CitationStyle.APA,
    sort_references: bool = True,
) -> list[str]:
    citation_style = normalize_style(style)
    metadata_items = [ensure_metadata(record) for record in records]

    if sort_references and citation_style != CitationStyle.IEEE:
        metadata_items.sort(
            key=lambda item: (
                author_surname(item.authors[0]).lower()
                if item.authors
                else item.title.lower(),
                str(item.year or ""),
            )
        )

    references = []

    for index, item in enumerate(metadata_items, start=1):
        references.append(
            generate_citation(
                item,
                citation_style,
                number=index if citation_style == CitationStyle.IEEE else None,
            )
        )

    return references


# ============================================================
# In-text citations
# ============================================================

def apa_in_text_citation(
    metadata: CitationMetadata | Mapping[str, Any],
    narrative: bool = False,
) -> str:
    item = ensure_metadata(metadata)
    year = str(item.year or "n.d.")

    if not item.authors:
        short_title = strip_terminal_punctuation(item.title)
        return f'("{short_title}", {year})'

    surnames = [author_surname(author) for author in item.authors]

    if len(surnames) == 1:
        author_text = surnames[0]
    elif len(surnames) == 2:
        author_text = f"{surnames[0]} & {surnames[1]}"
    else:
        author_text = f"{surnames[0]} et al."

    if narrative:
        return f"{author_text} ({year})"

    return f"({author_text}, {year})"


def harvard_in_text_citation(
    metadata: CitationMetadata | Mapping[str, Any],
) -> str:
    item = ensure_metadata(metadata)
    year = str(item.year or "n.d.")

    if not item.authors:
        return f"({strip_terminal_punctuation(item.title)}, {year})"

    surnames = [author_surname(author) for author in item.authors]

    if len(surnames) == 1:
        author_text = surnames[0]
    elif len(surnames) == 2:
        author_text = f"{surnames[0]} and {surnames[1]}"
    else:
        author_text = f"{surnames[0]} et al."

    return f"({author_text}, {year})"


def mla_in_text_citation(
    metadata: CitationMetadata | Mapping[str, Any],
    page: Optional[str] = None,
) -> str:
    item = ensure_metadata(metadata)

    if item.authors:
        author_text = author_surname(item.authors[0])
    else:
        author_text = f'"{strip_terminal_punctuation(item.title)}"'

    if page:
        return f"({author_text} {page})"

    return f"({author_text})"


def ieee_in_text_citation(number: int) -> str:
    if number < 1:
        raise ValueError("IEEE citation number must be at least 1.")

    return f"[{number}]"


def generate_in_text_citation(
    metadata: CitationMetadata | Mapping[str, Any],
    style: CitationStyle | str = CitationStyle.APA,
    narrative: bool = False,
    page: Optional[str] = None,
    number: Optional[int] = None,
) -> str:
    citation_style = normalize_style(style)

    if citation_style == CitationStyle.APA:
        return apa_in_text_citation(metadata, narrative=narrative)

    if citation_style in {CitationStyle.HARVARD, CitationStyle.CHICAGO}:
        return harvard_in_text_citation(metadata)

    if citation_style == CitationStyle.MLA:
        return mla_in_text_citation(metadata, page=page)

    if citation_style == CitationStyle.IEEE:
        if number is None:
            raise ValueError("IEEE in-text citation requires a number.")
        return ieee_in_text_citation(number)

    raise ValueError(
        "BibTeX does not use a normal in-text citation. "
        "Use the generated BibTeX key in your LaTeX document."
    )


# ============================================================
# Output and Streamlit helpers
# ============================================================

def references_to_text(
    records: Sequence[CitationMetadata | Mapping[str, Any]],
    style: CitationStyle | str = CitationStyle.APA,
) -> str:
    references = generate_reference_list(records, style=style)
    return "\n\n".join(references)


def references_to_bibtex(
    records: Sequence[CitationMetadata | Mapping[str, Any]],
) -> str:
    entries = [bibtex_citation(ensure_metadata(record)) for record in records]
    return "\n\n".join(entries)


def render_streamlit_citation_generator(st_module: Any = None) -> None:
    if st_module is None:
        try:
            import streamlit as st_module
        except Exception as exc:
            raise ImportError(
                "Streamlit is required for render_streamlit_citation_generator()."
            ) from exc

    st = st_module

    st.subheader("Citation Generator")

    style = st.selectbox(
        "Citation style",
        options=["APA", "IEEE", "MLA", "Chicago", "Harvard", "BibTeX"],
    )

    source_type = st.selectbox(
        "Source type",
        options=[
            "Journal Article",
            "Conference Paper",
            "Book",
            "Book Chapter",
            "Website",
            "Thesis",
            "Report",
        ],
    )

    title = st.text_input("Title")
    authors_text = st.text_input(
        "Authors",
        placeholder="Example: Asha Nair; Rahul Kumar",
    )
    year = st.text_input("Year")
    journal = st.text_input("Journal")
    conference = st.text_input("Conference")
    publisher = st.text_input("Publisher")
    institution = st.text_input("Institution or university")
    volume = st.text_input("Volume")
    issue = st.text_input("Issue")
    pages = st.text_input("Pages")
    doi = st.text_input("DOI")
    url = st.text_input("URL")

    if st.button("Generate Citation", type="primary"):
        if not title.strip():
            st.error("Please enter a title.")
            return

        metadata = {
            "title": title,
            "authors": [
                item.strip()
                for item in authors_text.split(";")
                if item.strip()
            ],
            "year": year or None,
            "source_type": source_type,
            "journal": journal or None,
            "conference": conference or None,
            "publisher": publisher or None,
            "institution": institution or None,
            "volume": volume or None,
            "issue": issue or None,
            "pages": pages or None,
            "doi": doi or None,
            "url": url or None,
        }

        try:
            citation = generate_citation(metadata, style=style)
            st.success("Citation generated successfully.")
            st.code(citation, language=None)

            if style.lower() != "bibtex":
                in_text = generate_in_text_citation(
                    metadata,
                    style=style,
                    number=1 if style.lower() == "ieee" else None,
                )
                st.markdown("**In-text citation**")
                st.code(in_text, language=None)

            st.download_button(
                "Download Citation",
                data=citation,
                file_name="citation.txt",
                mime="text/plain",
            )

        except Exception as exc:
            st.error(f"Unable to generate citation: {exc}")


__all__ = [
    "CitationMetadata",
    "CitationStyle",
    "SourceType",
    "apa_citation",
    "apa_in_text_citation",
    "bibtex_citation",
    "chicago_citation",
    "generate_citation",
    "generate_in_text_citation",
    "generate_reference_list",
    "harvard_citation",
    "harvard_in_text_citation",
    "ieee_citation",
    "ieee_in_text_citation",
    "metadata_from_mapping",
    "mla_citation",
    "mla_in_text_citation",
    "normalize_doi",
    "normalize_style",
    "normalize_url",
    "references_to_bibtex",
    "references_to_text",
    "render_streamlit_citation_generator",
]
