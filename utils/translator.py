"""
utils/translator.py
===================

Intermediate-level multilingual translation utilities for an AI Research Assistant.

Supported capabilities
----------------------
- Translate text between many languages
- Automatic source-language detection
- Hugging Face MarianMT translation
- GoogleTranslator fallback through deep-translator
- Chunking for long text
- Batch translation
- Research-paper section translation
- Language-code normalization
- Streamlit integration
- Graceful dependency handling
- Translation result metadata
- TXT and JSON export helpers

Recommended installation
------------------------
pip install transformers sentencepiece torch langdetect deep-translator streamlit

Example
-------
from utils.translator import translate_text

result = translate_text(
    "Artificial intelligence is changing research.",
    target_language="malayalam",
)

print(result.translated_text)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional, Sequence


# ============================================================
# Optional dependencies
# ============================================================

try:
    import torch
except Exception:
    torch = None

try:
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        pipeline,
    )
except Exception:
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None
    pipeline = None

try:
    from langdetect import detect as langdetect_detect
except Exception:
    langdetect_detect = None

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None


# ============================================================
# Constants
# ============================================================

LANGUAGE_CODES: dict[str, str] = {
    "afrikaans": "af",
    "albanian": "sq",
    "amharic": "am",
    "arabic": "ar",
    "armenian": "hy",
    "azerbaijani": "az",
    "basque": "eu",
    "belarusian": "be",
    "bengali": "bn",
    "bosnian": "bs",
    "bulgarian": "bg",
    "catalan": "ca",
    "cebuano": "ceb",
    "chinese": "zh",
    "chinese simplified": "zh-CN",
    "chinese traditional": "zh-TW",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "esperanto": "eo",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "galician": "gl",
    "georgian": "ka",
    "german": "de",
    "greek": "el",
    "gujarati": "gu",
    "haitian creole": "ht",
    "hausa": "ha",
    "hebrew": "iw",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "irish": "ga",
    "italian": "it",
    "japanese": "ja",
    "javanese": "jw",
    "kannada": "kn",
    "kazakh": "kk",
    "khmer": "km",
    "korean": "ko",
    "kurdish": "ku",
    "kyrgyz": "ky",
    "lao": "lo",
    "latin": "la",
    "latvian": "lv",
    "lithuanian": "lt",
    "luxembourgish": "lb",
    "macedonian": "mk",
    "malagasy": "mg",
    "malay": "ms",
    "malayalam": "ml",
    "maltese": "mt",
    "marathi": "mr",
    "mongolian": "mn",
    "myanmar": "my",
    "nepali": "ne",
    "norwegian": "no",
    "odia": "or",
    "pashto": "ps",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "punjabi": "pa",
    "romanian": "ro",
    "russian": "ru",
    "serbian": "sr",
    "sinhala": "si",
    "slovak": "sk",
    "slovenian": "sl",
    "somali": "so",
    "spanish": "es",
    "sundanese": "su",
    "swahili": "sw",
    "swedish": "sv",
    "tagalog": "tl",
    "tamil": "ta",
    "telugu": "te",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "urdu": "ur",
    "uzbek": "uz",
    "vietnamese": "vi",
    "welsh": "cy",
    "yiddish": "yi",
    "zulu": "zu",
}

CODE_TO_LANGUAGE: dict[str, str] = {
    code.lower(): name.title()
    for name, code in LANGUAGE_CODES.items()
}

MARIAN_LANGUAGE_CODES: dict[str, str] = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "iw": "he",
    "jw": "jv",
}

DEFAULT_MODEL_PREFIX = "Helsinki-NLP/opus-mt"


# ============================================================
# Data classes
# ============================================================

@dataclass
class TranslationConfig:
    default_source_language: str = "auto"
    default_target_language: str = "en"
    preferred_engine: str = "auto"
    chunk_size: int = 450
    max_new_tokens: int = 512
    num_beams: int = 4
    use_gpu: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranslationResult:
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    engine: str
    chunk_count: int
    success: bool
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
        )


# ============================================================
# Language helpers
# ============================================================

def clean_text(text: Any) -> str:
    if text is None:
        return ""

    value = str(text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_language(language: str) -> str:
    """
    Convert a language name or language code into a normalized code.
    """
    value = clean_text(language).lower()

    if not value:
        raise ValueError("Language cannot be empty.")

    if value in {"auto", "automatic", "detect"}:
        return "auto"

    if value in LANGUAGE_CODES:
        return LANGUAGE_CODES[value]

    all_codes = {code.lower(): code for code in LANGUAGE_CODES.values()}

    if value in all_codes:
        return all_codes[value]

    value_with_spaces = value.replace("_", " ").replace("-", " ")

    if value_with_spaces in LANGUAGE_CODES:
        return LANGUAGE_CODES[value_with_spaces]

    raise ValueError(
        f"Unsupported language: {language}. "
        "Use a supported language name or code."
    )


def language_name(language_code: str) -> str:
    code = clean_text(language_code).lower()

    if code == "auto":
        return "Automatic Detection"

    if code in CODE_TO_LANGUAGE:
        return CODE_TO_LANGUAGE[code]

    return code.upper()


def list_supported_languages() -> dict[str, str]:
    return {
        name.title(): code
        for name, code in sorted(LANGUAGE_CODES.items())
    }


def detect_language(text: str) -> str:
    value = clean_text(text)

    if not value:
        raise ValueError("Cannot detect the language of empty text.")

    if langdetect_detect is None:
        return "en"

    try:
        detected = langdetect_detect(value)
        return normalize_language(detected)
    except Exception:
        return "en"


def normalize_marian_code(language_code: str) -> str:
    value = language_code.lower()
    return MARIAN_LANGUAGE_CODES.get(value, value)


# ============================================================
# Text chunking
# ============================================================

def split_sentences(text: str) -> list[str]:
    value = clean_text(text)

    if not value:
        return []

    sentences = re.split(
        r"(?<=[.!?।！？])\s+|\n+",
        value,
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def split_long_sentence(
    sentence: str,
    max_characters: int,
) -> list[str]:
    words = sentence.split()

    if not words:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for word in words:
        additional = len(word) + (1 if current else 0)

        if current and current_length + additional > max_characters:
            chunks.append(" ".join(current))
            current = [word]
            current_length = len(word)
        else:
            current.append(word)
            current_length += additional

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_text(
    text: str,
    max_characters: int = 450,
) -> list[str]:
    """
    Split long text into translation-friendly chunks while preserving sentences.
    """
    if max_characters < 100:
        raise ValueError("max_characters must be at least 100.")

    sentences = split_sentences(text)

    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for sentence in sentences:
        if len(sentence) > max_characters:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_length = 0

            chunks.extend(
                split_long_sentence(sentence, max_characters)
            )
            continue

        additional = len(sentence) + (1 if current else 0)

        if current and current_length + additional > max_characters:
            chunks.append(" ".join(current))
            current = [sentence]
            current_length = len(sentence)
        else:
            current.append(sentence)
            current_length += additional

    if current:
        chunks.append(" ".join(current))

    return chunks


# ============================================================
# Hugging Face MarianMT engine
# ============================================================

def get_device(use_gpu: bool = True) -> int:
    if (
        use_gpu
        and torch is not None
        and torch.cuda.is_available()
    ):
        return 0

    return -1


def marian_model_name(
    source_language: str,
    target_language: str,
) -> str:
    source = normalize_marian_code(source_language)
    target = normalize_marian_code(target_language)
    return f"{DEFAULT_MODEL_PREFIX}-{source}-{target}"


@lru_cache(maxsize=8)
def load_marian_pipeline(
    source_language: str,
    target_language: str,
    use_gpu: bool = True,
):
    if pipeline is None:
        raise ImportError(
            "Transformers is not installed. "
            "Install it with: pip install transformers sentencepiece torch"
        )

    model_name = marian_model_name(
        source_language,
        target_language,
    )

    try:
        return pipeline(
            task="translation",
            model=model_name,
            tokenizer=model_name,
            device=get_device(use_gpu),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load MarianMT model '{model_name}'. "
            "This language pair may not have a direct MarianMT model."
        ) from exc


def translate_with_marian(
    text: str,
    source_language: str,
    target_language: str,
    *,
    max_new_tokens: int = 512,
    num_beams: int = 4,
    use_gpu: bool = True,
) -> str:
    translator = load_marian_pipeline(
        source_language,
        target_language,
        use_gpu,
    )

    try:
        output = translator(
            text,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
        )
    except TypeError:
        output = translator(text)

    if not output:
        raise RuntimeError("The MarianMT model returned no translation.")

    item = output[0]

    translated = (
        item.get("translation_text")
        or item.get("generated_text")
        or ""
    )

    if not translated:
        raise RuntimeError("The MarianMT model returned an empty translation.")

    return clean_text(translated)


# ============================================================
# Deep Translator engine
# ============================================================

def translate_with_google(
    text: str,
    source_language: str,
    target_language: str,
) -> str:
    if GoogleTranslator is None:
        raise ImportError(
            "deep-translator is not installed. "
            "Install it using: pip install deep-translator"
        )

    source = source_language if source_language != "auto" else "auto"

    try:
        translated = GoogleTranslator(
            source=source,
            target=target_language,
        ).translate(text)
    except Exception as exc:
        raise RuntimeError(
            "GoogleTranslator was unable to translate the text."
        ) from exc

    return clean_text(translated)


# ============================================================
# Translation service
# ============================================================

class MultiLanguageTranslator:
    """
    Intermediate-level multilingual translation service.
    """

    def __init__(
        self,
        config: Optional[TranslationConfig] = None,
    ) -> None:
        self.config = config or TranslationConfig()

    def translate(
        self,
        text: str,
        target_language: str,
        source_language: str = "auto",
        engine: Optional[str] = None,
    ) -> TranslationResult:
        original = clean_text(text)

        if not original:
            return TranslationResult(
                original_text="",
                translated_text="",
                source_language="",
                target_language="",
                engine="none",
                chunk_count=0,
                success=False,
                message="Text cannot be empty.",
            )

        try:
            target_code = normalize_language(target_language)
            source_code = normalize_language(source_language)
        except ValueError as exc:
            return TranslationResult(
                original_text=original,
                translated_text="",
                source_language=source_language,
                target_language=target_language,
                engine="none",
                chunk_count=0,
                success=False,
                message=str(exc),
            )

        if source_code == "auto":
            source_code = detect_language(original)

        if source_code == target_code:
            return TranslationResult(
                original_text=original,
                translated_text=original,
                source_language=source_code,
                target_language=target_code,
                engine="none",
                chunk_count=1,
                success=True,
                message="Source and target languages are identical.",
            )

        selected_engine = (
            clean_text(engine or self.config.preferred_engine)
            .lower()
        )

        if selected_engine not in {
            "auto",
            "marian",
            "huggingface",
            "google",
            "deep-translator",
        }:
            return TranslationResult(
                original_text=original,
                translated_text="",
                source_language=source_code,
                target_language=target_code,
                engine=selected_engine,
                chunk_count=0,
                success=False,
                message=f"Unsupported translation engine: {selected_engine}",
            )

        chunks = chunk_text(
            original,
            max_characters=self.config.chunk_size,
        )

        if not chunks:
            return TranslationResult(
                original_text=original,
                translated_text="",
                source_language=source_code,
                target_language=target_code,
                engine="none",
                chunk_count=0,
                success=False,
                message="No translatable content was found.",
            )

        translated_chunks: list[str] = []
        engines_used: list[str] = []

        for chunk in chunks:
            translated, used_engine = self._translate_chunk(
                chunk=chunk,
                source_language=source_code,
                target_language=target_code,
                engine=selected_engine,
            )
            translated_chunks.append(translated)
            engines_used.append(used_engine)

        translated_text = "\n\n".join(translated_chunks)

        unique_engines = list(dict.fromkeys(engines_used))
        engine_name = (
            unique_engines[0]
            if len(unique_engines) == 1
            else "mixed"
        )

        return TranslationResult(
            original_text=original,
            translated_text=translated_text,
            source_language=source_code,
            target_language=target_code,
            engine=engine_name,
            chunk_count=len(chunks),
            success=True,
            message="Translation completed successfully.",
        )

    def _translate_chunk(
        self,
        chunk: str,
        source_language: str,
        target_language: str,
        engine: str,
    ) -> tuple[str, str]:
        errors: list[str] = []

        use_marian = engine in {
            "auto",
            "marian",
            "huggingface",
        }

        use_google = engine in {
            "auto",
            "google",
            "deep-translator",
        }

        if use_marian:
            try:
                result = translate_with_marian(
                    chunk,
                    source_language,
                    target_language,
                    max_new_tokens=self.config.max_new_tokens,
                    num_beams=self.config.num_beams,
                    use_gpu=self.config.use_gpu,
                )
                return result, "marian"
            except Exception as exc:
                errors.append(f"MarianMT: {exc}")

        if use_google:
            try:
                result = translate_with_google(
                    chunk,
                    source_language,
                    target_language,
                )
                return result, "google"
            except Exception as exc:
                errors.append(f"GoogleTranslator: {exc}")

        raise RuntimeError(
            "Translation failed. " + " | ".join(errors)
        )

    def translate_batch(
        self,
        texts: Sequence[str],
        target_language: str,
        source_language: str = "auto",
        engine: Optional[str] = None,
    ) -> list[TranslationResult]:
        return [
            self.translate(
                text=text,
                source_language=source_language,
                target_language=target_language,
                engine=engine,
            )
            for text in texts
        ]

    def translate_sections(
        self,
        sections: Mapping[str, str],
        target_language: str,
        source_language: str = "auto",
        engine: Optional[str] = None,
    ) -> dict[str, TranslationResult]:
        return {
            section_name: self.translate(
                text=section_text,
                source_language=source_language,
                target_language=target_language,
                engine=engine,
            )
            for section_name, section_text in sections.items()
        }


# ============================================================
# Public wrapper functions
# ============================================================

def translate_text(
    text: str,
    target_language: str,
    source_language: str = "auto",
    engine: str = "auto",
    *,
    chunk_size: int = 450,
    use_gpu: bool = True,
) -> TranslationResult:
    """
    Translate text and return a TranslationResult object.
    """
    config = TranslationConfig(
        default_source_language=source_language,
        default_target_language=target_language,
        preferred_engine=engine,
        chunk_size=chunk_size,
        use_gpu=use_gpu,
    )

    translator = MultiLanguageTranslator(config)

    return translator.translate(
        text=text,
        source_language=source_language,
        target_language=target_language,
        engine=engine,
    )


def translate_text_only(
    text: str,
    target_language: str,
    source_language: str = "auto",
    engine: str = "auto",
) -> str:
    """
    Compatibility wrapper that returns only the translated text.
    """
    result = translate_text(
        text=text,
        source_language=source_language,
        target_language=target_language,
        engine=engine,
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.translated_text


def translate_research_sections(
    sections: Mapping[str, str],
    target_language: str,
    source_language: str = "auto",
    engine: str = "auto",
) -> dict[str, TranslationResult]:
    translator = MultiLanguageTranslator()

    return translator.translate_sections(
        sections=sections,
        source_language=source_language,
        target_language=target_language,
        engine=engine,
    )


def translate_batch(
    texts: Sequence[str],
    target_language: str,
    source_language: str = "auto",
    engine: str = "auto",
) -> list[TranslationResult]:
    translator = MultiLanguageTranslator()

    return translator.translate_batch(
        texts=texts,
        source_language=source_language,
        target_language=target_language,
        engine=engine,
    )


# ============================================================
# Export helpers
# ============================================================

def translation_to_text(result: TranslationResult) -> str:
    return result.translated_text


def translation_to_json(
    result: TranslationResult,
    indent: int = 2,
) -> str:
    return result.to_json(indent=indent)


def batch_results_to_json(
    results: Sequence[TranslationResult],
    indent: int = 2,
) -> str:
    return json.dumps(
        [result.to_dict() for result in results],
        ensure_ascii=False,
        indent=indent,
    )


# ============================================================
# Streamlit integration
# ============================================================

def render_streamlit_translator(
    st_module: Any = None,
) -> None:
    if st_module is None:
        try:
            import streamlit as st_module
        except Exception as exc:
            raise ImportError(
                "Streamlit is required for render_streamlit_translator()."
            ) from exc

    st = st_module

    st.subheader("Multi-Language Translator")

    language_options = list_supported_languages()
    language_names = list(language_options.keys())

    col1, col2 = st.columns(2)

    with col1:
        source_display = st.selectbox(
            "Source language",
            options=["Automatic Detection", *language_names],
            index=0,
        )

    with col2:
        default_target_index = (
            language_names.index("Malayalam")
            if "Malayalam" in language_names
            else 0
        )

        target_display = st.selectbox(
            "Target language",
            options=language_names,
            index=default_target_index,
        )

    engine_display = st.selectbox(
        "Translation engine",
        options=[
            "Auto",
            "MarianMT (Hugging Face)",
            "GoogleTranslator",
        ],
    )

    input_text = st.text_area(
        "Enter research text",
        height=220,
        placeholder=(
            "Paste an abstract, conclusion, research note, "
            "or any text to translate."
        ),
    )

    engine_map = {
        "Auto": "auto",
        "MarianMT (Hugging Face)": "marian",
        "GoogleTranslator": "google",
    }

    source_language = (
        "auto"
        if source_display == "Automatic Detection"
        else language_options[source_display]
    )
    target_language = language_options[target_display]
    selected_engine = engine_map[engine_display]

    if st.button("Translate", type="primary"):
        if not input_text.strip():
            st.warning("Please enter text to translate.")
            return

        with st.spinner("Translating text..."):
            try:
                result = translate_text(
                    text=input_text,
                    source_language=source_language,
                    target_language=target_language,
                    engine=selected_engine,
                )
            except Exception as exc:
                st.error(f"Translation failed: {exc}")
                return

        if not result.success:
            st.error(result.message)
            return

        st.success("Translation completed.")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric(
            "Detected Source",
            language_name(result.source_language),
        )
        metric2.metric(
            "Target",
            language_name(result.target_language),
        )
        metric3.metric(
            "Engine",
            result.engine.title(),
        )

        st.text_area(
            "Translated text",
            value=result.translated_text,
            height=260,
        )

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                "Download Translation (TXT)",
                data=result.translated_text,
                file_name="translated_text.txt",
                mime="text/plain",
            )

        with download_col2:
            st.download_button(
                "Download Translation Details (JSON)",
                data=result.to_json(),
                file_name="translation_result.json",
                mime="application/json",
            )


# ============================================================
# Compatibility aliases
# ============================================================

def get_supported_languages() -> dict[str, str]:
    return list_supported_languages()


def auto_detect_language(text: str) -> str:
    return detect_language(text)


__all__ = [
    "CODE_TO_LANGUAGE",
    "LANGUAGE_CODES",
    "MultiLanguageTranslator",
    "TranslationConfig",
    "TranslationResult",
    "auto_detect_language",
    "batch_results_to_json",
    "chunk_text",
    "clean_text",
    "detect_language",
    "get_supported_languages",
    "language_name",
    "list_supported_languages",
    "normalize_language",
    "render_streamlit_translator",
    "translate_batch",
    "translate_research_sections",
    "translate_text",
    "translate_text_only",
    "translation_to_json",
    "translation_to_text",
]
