"""
utils/voice.py
==============

Intermediate-level Text-to-Speech utilities for an AI Research Assistant.

Features
--------
- Convert text to MP3 using gTTS
- Offline text-to-speech using pyttsx3
- Automatic engine fallback
- Multi-language support
- Long-text chunking
- Temporary or permanent audio files
- Streamlit integration
- Downloadable audio output
- Compatibility wrapper: text_to_speech()

Recommended installation
------------------------
pip install gTTS pyttsx3 streamlit

Example
-------
from utils.voice import text_to_speech

audio_path = text_to_speech(
    text="Artificial intelligence is changing research.",
    language="en",
)

print(audio_path)
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence


# ============================================================
# Optional dependencies
# ============================================================

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None


# ============================================================
# Language support
# ============================================================

LANGUAGE_CODES: dict[str, str] = {
    "afrikaans": "af",
    "arabic": "ar",
    "bengali": "bn",
    "catalan": "ca",
    "chinese": "zh-CN",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "gujarati": "gu",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "kannada": "kn",
    "korean": "ko",
    "latin": "la",
    "malay": "ms",
    "malayalam": "ml",
    "marathi": "mr",
    "nepali": "ne",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "punjabi": "pa",
    "romanian": "ro",
    "russian": "ru",
    "serbian": "sr",
    "slovak": "sk",
    "spanish": "es",
    "swahili": "sw",
    "swedish": "sv",
    "tamil": "ta",
    "telugu": "te",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "urdu": "ur",
    "vietnamese": "vi",
    "welsh": "cy",
}

CODE_TO_LANGUAGE: dict[str, str] = {
    code.lower(): name.title()
    for name, code in LANGUAGE_CODES.items()
}


# ============================================================
# Data classes
# ============================================================

@dataclass
class VoiceConfig:
    engine: str = "auto"
    language: str = "en"
    slow: bool = False
    rate: int = 170
    volume: float = 1.0
    chunk_size: int = 3500
    delete_existing: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VoiceResult:
    audio_path: str
    engine: str
    language: str
    text_length: int
    chunk_count: int
    success: bool
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# General helpers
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
    value = clean_text(language).lower()

    if not value:
        return "en"

    if value in LANGUAGE_CODES:
        return LANGUAGE_CODES[value]

    all_codes = {code.lower(): code for code in LANGUAGE_CODES.values()}

    if value in all_codes:
        return all_codes[value]

    raise ValueError(
        f"Unsupported language: {language}. "
        "Use a supported language name or code."
    )


def language_name(language_code: str) -> str:
    code = clean_text(language_code).lower()
    return CODE_TO_LANGUAGE.get(code, code.upper())


def list_supported_languages() -> dict[str, str]:
    return {
        name.title(): code
        for name, code in sorted(LANGUAGE_CODES.items())
    }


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


def chunk_text(
    text: str,
    max_characters: int = 3500,
) -> list[str]:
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
            words = sentence.split()
            partial: list[str] = []
            partial_length = 0

            if current:
                chunks.append(" ".join(current))
                current = []
                current_length = 0

            for word in words:
                additional = len(word) + (1 if partial else 0)

                if partial and partial_length + additional > max_characters:
                    chunks.append(" ".join(partial))
                    partial = [word]
                    partial_length = len(word)
                else:
                    partial.append(word)
                    partial_length += additional

            if partial:
                chunks.append(" ".join(partial))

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


def _default_output_path(
    text: str,
    extension: str,
) -> Path:
    digest = hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()[:12]

    directory = Path(tempfile.gettempdir()) / "ai_research_assistant_audio"
    directory.mkdir(parents=True, exist_ok=True)

    return directory / f"speech_{digest}.{extension}"


def _prepare_output_path(
    output_path: Optional[str | Path],
    extension: str,
    text: str,
    delete_existing: bool,
) -> Path:
    if output_path is None:
        path = _default_output_path(text, extension)
    else:
        path = Path(output_path)

        if path.suffix.lower() != f".{extension.lower()}":
            path = path.with_suffix(f".{extension}")

        path.parent.mkdir(parents=True, exist_ok=True)

    if delete_existing and path.exists():
        path.unlink()

    return path


# ============================================================
# gTTS engine
# ============================================================

def text_to_speech_gtts(
    text: str,
    language: str = "en",
    output_path: Optional[str | Path] = None,
    *,
    slow: bool = False,
    delete_existing: bool = True,
) -> str:
    if gTTS is None:
        raise ImportError(
            "gTTS is not installed. Install it using: pip install gTTS"
        )

    value = clean_text(text)

    if not value:
        raise ValueError("Text cannot be empty.")

    language_code = normalize_language(language)
    path = _prepare_output_path(
        output_path=output_path,
        extension="mp3",
        text=value,
        delete_existing=delete_existing,
    )

    try:
        tts = gTTS(
            text=value,
            lang=language_code,
            slow=slow,
        )
        tts.save(str(path))
    except Exception as exc:
        raise RuntimeError(
            "gTTS failed to generate audio. "
            "Check your internet connection and language code."
        ) from exc

    return str(path)


# ============================================================
# pyttsx3 engine
# ============================================================

def _find_pyttsx3_voice(
    engine: Any,
    language_code: str,
) -> Optional[str]:
    try:
        voices = engine.getProperty("voices")
    except Exception:
        return None

    target = language_code.lower()

    for voice in voices:
        attributes = " ".join(
            [
                str(getattr(voice, "id", "")),
                str(getattr(voice, "name", "")),
                str(getattr(voice, "languages", "")),
            ]
        ).lower()

        if target in attributes:
            return getattr(voice, "id", None)

    return None


def text_to_speech_offline(
    text: str,
    language: str = "en",
    output_path: Optional[str | Path] = None,
    *,
    rate: int = 170,
    volume: float = 1.0,
    delete_existing: bool = True,
) -> str:
    if pyttsx3 is None:
        raise ImportError(
            "pyttsx3 is not installed. Install it using: pip install pyttsx3"
        )

    value = clean_text(text)

    if not value:
        raise ValueError("Text cannot be empty.")

    language_code = normalize_language(language)
    path = _prepare_output_path(
        output_path=output_path,
        extension="wav",
        text=value,
        delete_existing=delete_existing,
    )

    engine = pyttsx3.init()
    engine.setProperty("rate", int(rate))
    engine.setProperty(
        "volume",
        max(0.0, min(1.0, float(volume))),
    )

    voice_id = _find_pyttsx3_voice(
        engine,
        language_code,
    )

    if voice_id:
        engine.setProperty("voice", voice_id)

    try:
        engine.save_to_file(value, str(path))
        engine.runAndWait()
        engine.stop()
    except Exception as exc:
        try:
            engine.stop()
        except Exception:
            pass

        raise RuntimeError(
            "pyttsx3 failed to generate offline audio."
        ) from exc

    if not path.exists():
        raise RuntimeError(
            "pyttsx3 did not create the expected audio file."
        )

    return str(path)


# ============================================================
# Main voice service
# ============================================================

class TextToSpeechService:
    def __init__(
        self,
        config: Optional[VoiceConfig] = None,
    ) -> None:
        self.config = config or VoiceConfig()

    def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
        output_path: Optional[str | Path] = None,
        engine: Optional[str] = None,
    ) -> VoiceResult:
        value = clean_text(text)

        if not value:
            return VoiceResult(
                audio_path="",
                engine="none",
                language="",
                text_length=0,
                chunk_count=0,
                success=False,
                message="Text cannot be empty.",
            )

        selected_language = normalize_language(
            language or self.config.language
        )

        selected_engine = clean_text(
            engine or self.config.engine
        ).lower()

        if selected_engine not in {
            "auto",
            "gtts",
            "google",
            "offline",
            "pyttsx3",
        }:
            return VoiceResult(
                audio_path="",
                engine=selected_engine,
                language=selected_language,
                text_length=len(value),
                chunk_count=0,
                success=False,
                message=f"Unsupported TTS engine: {selected_engine}",
            )

        chunks = chunk_text(
            value,
            max_characters=self.config.chunk_size,
        )

        if len(chunks) > 1:
            value = " ".join(chunks)

        errors: list[str] = []

        if selected_engine in {"auto", "gtts", "google"}:
            try:
                path = text_to_speech_gtts(
                    text=value,
                    language=selected_language,
                    output_path=output_path,
                    slow=self.config.slow,
                    delete_existing=self.config.delete_existing,
                )

                return VoiceResult(
                    audio_path=path,
                    engine="gtts",
                    language=selected_language,
                    text_length=len(value),
                    chunk_count=len(chunks),
                    success=True,
                    message="Audio generated successfully.",
                )
            except Exception as exc:
                errors.append(f"gTTS: {exc}")

        if selected_engine in {"auto", "offline", "pyttsx3"}:
            try:
                offline_path = output_path

                if offline_path is not None:
                    offline_path = Path(offline_path).with_suffix(".wav")

                path = text_to_speech_offline(
                    text=value,
                    language=selected_language,
                    output_path=offline_path,
                    rate=self.config.rate,
                    volume=self.config.volume,
                    delete_existing=self.config.delete_existing,
                )

                return VoiceResult(
                    audio_path=path,
                    engine="pyttsx3",
                    language=selected_language,
                    text_length=len(value),
                    chunk_count=len(chunks),
                    success=True,
                    message="Offline audio generated successfully.",
                )
            except Exception as exc:
                errors.append(f"pyttsx3: {exc}")

        return VoiceResult(
            audio_path="",
            engine=selected_engine,
            language=selected_language,
            text_length=len(value),
            chunk_count=len(chunks),
            success=False,
            message="Text-to-speech failed. " + " | ".join(errors),
        )


# ============================================================
# Public wrapper functions
# ============================================================

def text_to_speech(
    text: str,
    language: str = "en",
    output_path: Optional[str | Path] = None,
    engine: str = "auto",
    *,
    slow: bool = False,
    rate: int = 170,
    volume: float = 1.0,
    return_result: bool = False,
) -> str | VoiceResult:
    """
    Main compatibility function.

    By default, returns the generated audio file path.
    Set return_result=True to receive VoiceResult metadata.
    """
    config = VoiceConfig(
        engine=engine,
        language=language,
        slow=slow,
        rate=rate,
        volume=volume,
    )

    service = TextToSpeechService(config)

    result = service.synthesize(
        text=text,
        language=language,
        output_path=output_path,
        engine=engine,
    )

    if return_result:
        return result

    if not result.success:
        raise RuntimeError(result.message)

    return result.audio_path


def generate_audio(
    text: str,
    language: str = "en",
    output_path: Optional[str | Path] = None,
) -> str:
    return str(
        text_to_speech(
            text=text,
            language=language,
            output_path=output_path,
        )
    )


def create_speech(
    text: str,
    language: str = "en",
) -> str:
    return generate_audio(
        text=text,
        language=language,
    )


def read_audio_bytes(
    audio_path: str | Path,
) -> bytes:
    path = Path(audio_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Audio file was not found: {path}"
        )

    return path.read_bytes()


def delete_audio_file(
    audio_path: str | Path,
) -> bool:
    path = Path(audio_path)

    if not path.exists():
        return False

    path.unlink()
    return True


# ============================================================
# Streamlit integration
# ============================================================

def render_streamlit_tts(
    st_module: Any = None,
) -> None:
    if st_module is None:
        try:
            import streamlit as st_module
        except Exception as exc:
            raise ImportError(
                "Streamlit is required for render_streamlit_tts()."
            ) from exc

    st = st_module

    st.subheader("Text-to-Speech")

    languages = list_supported_languages()
    language_names = list(languages.keys())

    default_index = (
        language_names.index("English")
        if "English" in language_names
        else 0
    )

    selected_language_name = st.selectbox(
        "Language",
        options=language_names,
        index=default_index,
    )

    selected_engine_display = st.selectbox(
        "Speech engine",
        options=[
            "Automatic",
            "gTTS (Online)",
            "pyttsx3 (Offline)",
        ],
    )

    text = st.text_area(
        "Enter text",
        height=220,
        placeholder=(
            "Enter a summary, answer, research note, "
            "or translated text to convert into speech."
        ),
    )

    slow = st.checkbox(
        "Slow speech",
        value=False,
    )

    engine_map = {
        "Automatic": "auto",
        "gTTS (Online)": "gtts",
        "pyttsx3 (Offline)": "pyttsx3",
    }

    if st.button("Generate Audio", type="primary"):
        if not text.strip():
            st.warning("Please enter text.")
            return

        with st.spinner("Generating audio..."):
            try:
                result = text_to_speech(
                    text=text,
                    language=languages[selected_language_name],
                    engine=engine_map[selected_engine_display],
                    slow=slow,
                    return_result=True,
                )
            except Exception as exc:
                st.error(f"Audio generation failed: {exc}")
                return

        if not result.success:
            st.error(result.message)
            return

        st.success("Audio generated successfully.")

        audio_bytes = read_audio_bytes(
            result.audio_path
        )

        mime_type = (
            "audio/mpeg"
            if result.audio_path.lower().endswith(".mp3")
            else "audio/wav"
        )

        st.audio(
            audio_bytes,
            format=mime_type,
        )

        st.download_button(
            "Download Audio",
            data=audio_bytes,
            file_name=Path(result.audio_path).name,
            mime=mime_type,
        )

        st.caption(
            f"Engine: {result.engine} | "
            f"Language: {language_name(result.language)} | "
            f"Characters: {result.text_length}"
        )


__all__ = [
    "CODE_TO_LANGUAGE",
    "LANGUAGE_CODES",
    "TextToSpeechService",
    "VoiceConfig",
    "VoiceResult",
    "chunk_text",
    "clean_text",
    "create_speech",
    "delete_audio_file",
    "generate_audio",
    "language_name",
    "list_supported_languages",
    "normalize_language",
    "read_audio_bytes",
    "render_streamlit_tts",
    "text_to_speech",
    "text_to_speech_gtts",
    "text_to_speech_offline",
]
