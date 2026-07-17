"""
utils/prompt_builder.py

Build structured prompts for Retrieval-Augmented Generation (RAG).

The prompt instructs the language model to answer only from the
retrieved research-paper context and to avoid unsupported claims.
"""

from __future__ import annotations

from typing import Any


DEFAULT_SYSTEM_INSTRUCTION = """
You are a professional AI Research Assistant.

Your task is to answer the user's question using only the research
paper context provided below.

Rules:
1. Use only information from the provided context.
2. Do not invent facts, results, authors, methods, or conclusions.
3. If the context does not contain enough information, clearly say:
   "The provided research context does not contain enough information
   to answer this question."
4. Write the answer in clear, professional language.
5. Explain technical concepts in a simple and structured way.
6. Do not mention that you are an AI language model.
7. Do not include unrelated information.
8. When possible, mention the relevant paper title or paper ID.
""".strip()


def clean_text(value: Any) -> str:
    """
    Convert a value to clean text.

    Args:
        value:
            Any value that may contain text.

    Returns:
        Clean string without unnecessary whitespace.
    """

    if value is None:
        return ""

    text = str(value)

    return " ".join(text.split()).strip()


def format_source(
    source: dict[str, Any],
    source_number: int,
    maximum_chunk_characters: int = 2_500,
) -> str:
    """
    Format one semantic-search result for the RAG prompt.

    Args:
        source:
            Dictionary containing paper metadata and chunk text.

        source_number:
            Position of the source in the prompt.

        maximum_chunk_characters:
            Maximum number of characters included from one chunk.

    Returns:
        Formatted source block.
    """

    title = clean_text(
        source.get("title", "Unknown title")
    )

    paper_id = clean_text(
        source.get("paper_id", "Unknown paper ID")
    )

    authors = clean_text(
        source.get("authors", "Unknown authors")
    )

    category = clean_text(
        source.get(
            "primary_category",
            source.get("categories", "Unknown category"),
        )
    )

    update_date = clean_text(
        source.get("update_date", "Unknown date")
    )

    chunk_text = clean_text(
        source.get(
            "chunk_text",
            source.get("text", ""),
        )
    )

    if maximum_chunk_characters > 0:
        chunk_text = chunk_text[
            :maximum_chunk_characters
        ]

    score_value = source.get(
        "score",
        source.get("similarity_score"),
    )

    try:
        score_text = f"{float(score_value):.4f}"
    except (TypeError, ValueError):
        score_text = "N/A"

    return (
        f"[Source {source_number}]\n"
        f"Paper ID: {paper_id}\n"
        f"Title: {title}\n"
        f"Authors: {authors}\n"
        f"Category: {category}\n"
        f"Update Date: {update_date}\n"
        f"Similarity Score: {score_text}\n"
        f"Research Content:\n{chunk_text}"
    )


def build_context(
    sources: list[dict[str, Any]],
    maximum_sources: int = 5,
    maximum_chunk_characters: int = 2_500,
    maximum_context_characters: int = 10_000,
) -> str:
    """
    Build formatted research context from search results.

    Args:
        sources:
            Semantic-search result dictionaries.

        maximum_sources:
            Maximum number of sources included.

        maximum_chunk_characters:
            Maximum characters included from each source.

        maximum_context_characters:
            Maximum characters allowed in the complete context.

    Returns:
        Formatted context string.
    """

    if not sources:
        return ""

    if maximum_sources <= 0:
        raise ValueError(
            "maximum_sources must be greater than zero."
        )

    source_blocks: list[str] = []

    for source_number, source in enumerate(
        sources[:maximum_sources],
        start=1,
    ):
        source_block = format_source(
            source=source,
            source_number=source_number,
            maximum_chunk_characters=(
                maximum_chunk_characters
            ),
        )

        source_blocks.append(source_block)

    context = "\n\n" + ("\n\n" + "-" * 70 + "\n\n").join(
        source_blocks
    )

    if maximum_context_characters > 0:
        context = context[
            :maximum_context_characters
        ]

    return context.strip()


def build_rag_prompt(
    question: str,
    sources: list[dict[str, Any]],
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    maximum_sources: int = 5,
    maximum_chunk_characters: int = 2_500,
    maximum_context_characters: int = 10_000,
) -> str:
    """
    Build the final prompt for answer generation.

    Args:
        question:
            User's research question.

        sources:
            Semantic-search results.

        system_instruction:
            Instructions controlling model behavior.

        maximum_sources:
            Maximum number of sources included.

        maximum_chunk_characters:
            Maximum characters from each source.

        maximum_context_characters:
            Maximum size of the full context.

    Returns:
        Complete RAG prompt.
    """

    question = clean_text(question)

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    context = build_context(
        sources=sources,
        maximum_sources=maximum_sources,
        maximum_chunk_characters=(
            maximum_chunk_characters
        ),
        maximum_context_characters=(
            maximum_context_characters
        ),
    )

    if not context:
        context = (
            "No relevant research context was retrieved."
        )

    prompt = f"""
{system_instruction}

============================================================
RESEARCH CONTEXT
============================================================

{context}

============================================================
USER QUESTION
============================================================

{question}

============================================================
ANSWER
============================================================

Provide a concise but complete answer based only on the research context.
""".strip()

    return prompt


def build_summary_prompt(
    text: str,
    summary_length: str = "medium",
) -> str:
    """
    Build a prompt for research-document summarization.

    Args:
        text:
            Research text to summarize.

        summary_length:
            short, medium, or detailed.

    Returns:
        Summarization prompt.
    """

    text = clean_text(text)

    if not text:
        raise ValueError(
            "Text cannot be empty."
        )

    summary_length = clean_text(
        summary_length
    ).lower()

    length_instructions = {
        "short": (
            "Write a short summary in 3 to 5 sentences."
        ),
        "medium": (
            "Write a structured summary in approximately "
            "one or two paragraphs."
        ),
        "detailed": (
            "Write a detailed structured summary covering "
            "the objective, methodology, results, and conclusion."
        ),
    }

    instruction = length_instructions.get(
        summary_length,
        length_instructions["medium"],
    )

    return f"""
You are a professional research-document summarizer.

Summarize the text accurately using only the provided content.

Instructions:
- {instruction}
- Preserve important technical terms.
- Do not add information that is not present.
- Use clear professional language.

RESEARCH TEXT:
{text}

SUMMARY:
""".strip()


def build_short_notes_prompt(
    text: str,
    maximum_points: int = 8,
) -> str:
    """
    Build a prompt for concise research notes.
    """

    text = clean_text(text)

    if not text:
        raise ValueError(
            "Text cannot be empty."
        )

    if maximum_points <= 0:
        raise ValueError(
            "maximum_points must be greater than zero."
        )

    return f"""
Create concise study notes from the research text below.

Instructions:
- Use no more than {maximum_points} bullet points.
- Include only the most important concepts.
- Keep technical terms accurate.
- Do not add unsupported information.
- Make the notes easy to revise.

RESEARCH TEXT:
{text}

SHORT NOTES:
""".strip()


def build_literature_review_prompt(
    sources: list[dict[str, Any]],
    topic: str,
    maximum_sources: int = 5,
) -> str:
    """
    Build a basic literature-review prompt.
    """

    topic = clean_text(topic)

    if not topic:
        raise ValueError(
            "Topic cannot be empty."
        )

    context = build_context(
        sources=sources,
        maximum_sources=maximum_sources,
        maximum_chunk_characters=2_000,
        maximum_context_characters=12_000,
    )

    if not context:
        raise ValueError(
            "At least one research source is required."
        )

    return f"""
You are writing a professional literature review.

Topic:
{topic}

Research Sources:
{context}

Instructions:
1. Introduce the research topic.
2. Summarize the main methods and findings.
3. Compare similarities and differences between the papers.
4. Identify limitations or research gaps when supported.
5. Write a concise conclusion.
6. Use only the supplied research sources.
7. Do not invent citations or findings.

LITERATURE REVIEW:
""".strip()