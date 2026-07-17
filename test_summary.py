"""
utils/summarizer.py
===================

Advanced summarization module for the Professional AI Research Assistant.

Supported models:
- BART
- FLAN-T5
- Pegasus

Supported features:
- Standard summaries
- Bullet-point summaries
- Key findings extraction
- Short notes generation
- Abstract summarization
- Research conclusion generation
- Long-document chunking
- GPU/CPU auto-detection
- Cached model loading
- Streamlit-compatible progress callbacks

The remaining summarization functions are added in Parts 2 and 3.
"""

from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Optional

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Pipeline,
    pipeline,
)


# =========================================================
# Logging
# =========================================================

LOGGER = logging.getLogger(__name__)

if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )


# =========================================================
# Type aliases
# =========================================================

ProgressCallback = Callable[[float, str], None]


# =========================================================
# Supported summarization models
# =========================================================

class SummarizationModel(str, Enum):
    """
    Supported summarization model identifiers.
    """

    BART = "bart"
    FLAN_T5 = "flan-t5"
    PEGASUS = "pegasus"


class SummaryType(str, Enum):
    """
    Supported summary output formats.
    """

    STANDARD = "standard"
    BULLET_POINTS = "bullet_points"
    KEY_FINDINGS = "key_findings"
    SHORT_NOTES = "short_notes"
    ABSTRACT = "abstract"
    CONCLUSION = "conclusion"
    EXECUTIVE = "executive"
    SECTION_WISE = "section_wise"


# =========================================================
# Model configuration
# =========================================================

@dataclass(frozen=True)
class ModelConfiguration:
    """
    Configuration for one summarization model.
    """

    key: SummarizationModel
    model_name: str
    task: str
    max_input_tokens: int
    default_max_output_tokens: int
    default_min_output_tokens: int
    supports_instruction_prompt: bool
    description: str


MODEL_CONFIGURATIONS: dict[
    SummarizationModel,
    ModelConfiguration,
] = {
    SummarizationModel.BART: ModelConfiguration(
        key=SummarizationModel.BART,
        model_name="facebook/bart-large-cnn",
        task="summarization",
        max_input_tokens=1024,
        default_max_output_tokens=180,
        default_min_output_tokens=50,
        supports_instruction_prompt=False,
        description=(
            "High-quality abstractive summarization for articles "
            "and research text."
        ),
    ),
    SummarizationModel.FLAN_T5: ModelConfiguration(
        key=SummarizationModel.FLAN_T5,
        model_name="google/flan-t5-base",
        task="text2text-generation",
        max_input_tokens=512,
        default_max_output_tokens=220,
        default_min_output_tokens=40,
        supports_instruction_prompt=True,
        description=(
            "Instruction-following model suitable for structured "
            "summaries, findings, notes and conclusions."
        ),
    ),
    SummarizationModel.PEGASUS: ModelConfiguration(
        key=SummarizationModel.PEGASUS,
        model_name="google/pegasus-xsum",
        task="summarization",
        max_input_tokens=512,
        default_max_output_tokens=120,
        default_min_output_tokens=30,
        supports_instruction_prompt=False,
        description=(
            "Concise abstractive summarization model suitable "
            "for compact summaries."
        ),
    ),
}


# =========================================================
# Summarization settings
# =========================================================

@dataclass
class SummarizationSettings:
    """
    Runtime generation settings.
    """

    model: SummarizationModel = SummarizationModel.BART
    summary_type: SummaryType = SummaryType.STANDARD
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    num_beams: int = 4
    length_penalty: float = 1.0
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 3
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 0.95
    chunk_overlap_tokens: int = 80
    combine_chunk_summaries: bool = True

    def validate(self) -> None:
        """
        Validate generation settings.
        """

        if self.max_length is not None and self.max_length <= 0:
            raise ValueError(
                "max_length must be greater than zero."
            )

        if self.min_length is not None and self.min_length < 0:
            raise ValueError(
                "min_length cannot be negative."
            )

        if (
            self.max_length is not None
            and self.min_length is not None
            and self.min_length >= self.max_length
        ):
            raise ValueError(
                "min_length must be smaller than max_length."
            )

        if self.num_beams < 1:
            raise ValueError(
                "num_beams must be at least 1."
            )

        if self.length_penalty <= 0:
            raise ValueError(
                "length_penalty must be greater than zero."
            )

        if self.repetition_penalty <= 0:
            raise ValueError(
                "repetition_penalty must be greater than zero."
            )

        if self.no_repeat_ngram_size < 0:
            raise ValueError(
                "no_repeat_ngram_size cannot be negative."
            )

        if not 0 < self.top_p <= 1:
            raise ValueError(
                "top_p must be between 0 and 1."
            )

        if self.temperature <= 0:
            raise ValueError(
                "temperature must be greater than zero."
            )

        if self.chunk_overlap_tokens < 0:
            raise ValueError(
                "chunk_overlap_tokens cannot be negative."
            )


# =========================================================
# Summarization result
# =========================================================

@dataclass
class SummarizationResult:
    """
    Structured result returned by the summarizer.
    """

    summary: str
    model_key: str
    model_name: str
    summary_type: str
    device: str
    input_word_count: int
    output_word_count: int
    input_character_count: int
    output_character_count: int
    chunks_processed: int
    compression_ratio: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result to a serializable dictionary.
        """

        return {
            "summary": self.summary,
            "model_key": self.model_key,
            "model_name": self.model_name,
            "summary_type": self.summary_type,
            "device": self.device,
            "input_word_count": self.input_word_count,
            "output_word_count": self.output_word_count,
            "input_character_count": (
                self.input_character_count
            ),
            "output_character_count": (
                self.output_character_count
            ),
            "chunks_processed": self.chunks_processed,
            "compression_ratio": self.compression_ratio,
            "metadata": self.metadata,
        }


# =========================================================
# Device detection
# =========================================================

def detect_device() -> dict[str, Any]:
    """
    Detect the best available inference device.

    Priority:
    1. CUDA GPU
    2. Apple Metal Performance Shaders
    3. CPU
    """

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()

        try:
            device_name = torch.cuda.get_device_name(
                device_index
            )
        except Exception:
            device_name = "CUDA GPU"

        return {
            "device_type": "cuda",
            "pipeline_device": device_index,
            "torch_device": torch.device(
                f"cuda:{device_index}"
            ),
            "device_name": device_name,
            "gpu_available": True,
        }

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return {
            "device_type": "mps",
            "pipeline_device": -1,
            "torch_device": torch.device("mps"),
            "device_name": "Apple MPS",
            "gpu_available": True,
        }

    return {
        "device_type": "cpu",
        "pipeline_device": -1,
        "torch_device": torch.device("cpu"),
        "device_name": "CPU",
        "gpu_available": False,
    }


def get_device_label() -> str:
    """
    Return a user-friendly device label.
    """

    device_info = detect_device()

    return (
        f"{device_info['device_type'].upper()} — "
        f"{device_info['device_name']}"
    )


# =========================================================
# Text cleaning
# =========================================================

def clean_text(text: Any) -> str:
    """
    Clean and normalize input text.

    Removes:
    - Repeated whitespace
    - Excessive blank lines
    - Null characters
    - Broken spacing
    """

    if text is None:
        return ""

    cleaned = str(text)

    cleaned = cleaned.replace("\x00", " ")
    cleaned = cleaned.replace("\r\n", "\n")
    cleaned = cleaned.replace("\r", "\n")

    cleaned = re.sub(
        r"[ \t]+",
        " ",
        cleaned,
    )

    cleaned = re.sub(
        r"\n{3,}",
        "\n\n",
        cleaned,
    )

    cleaned = re.sub(
        r" +\n",
        "\n",
        cleaned,
    )

    cleaned = re.sub(
        r"\n +",
        "\n",
        cleaned,
    )

    return cleaned.strip()


def normalize_model_key(
    model: str | SummarizationModel,
) -> SummarizationModel:
    """
    Convert a string model name into a supported enum value.
    """

    if isinstance(model, SummarizationModel):
        return model

    cleaned_model = clean_text(model).lower()

    aliases = {
        "bart": SummarizationModel.BART,
        "facebook/bart-large-cnn": (
            SummarizationModel.BART
        ),
        "bart-large-cnn": SummarizationModel.BART,
        "flan": SummarizationModel.FLAN_T5,
        "flan-t5": SummarizationModel.FLAN_T5,
        "flan_t5": SummarizationModel.FLAN_T5,
        "google/flan-t5-base": (
            SummarizationModel.FLAN_T5
        ),
        "pegasus": SummarizationModel.PEGASUS,
        "google/pegasus-xsum": (
            SummarizationModel.PEGASUS
        ),
        "pegasus-xsum": SummarizationModel.PEGASUS,
    }

    if cleaned_model not in aliases:
        supported = ", ".join(
            item.value for item in SummarizationModel
        )

        raise ValueError(
            f"Unsupported summarization model: {model}. "
            f"Supported models: {supported}."
        )

    return aliases[cleaned_model]


def normalize_summary_type(
    summary_type: str | SummaryType,
) -> SummaryType:
    """
    Convert a summary-type string into an enum value.
    """

    if isinstance(summary_type, SummaryType):
        return summary_type

    cleaned_type = (
        clean_text(summary_type)
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "standard": SummaryType.STANDARD,
        "summary": SummaryType.STANDARD,
        "bullet": SummaryType.BULLET_POINTS,
        "bullets": SummaryType.BULLET_POINTS,
        "bullet_points": SummaryType.BULLET_POINTS,
        "key_findings": SummaryType.KEY_FINDINGS,
        "findings": SummaryType.KEY_FINDINGS,
        "short_notes": SummaryType.SHORT_NOTES,
        "notes": SummaryType.SHORT_NOTES,
        "abstract": SummaryType.ABSTRACT,
        "conclusion": SummaryType.CONCLUSION,
        "executive": SummaryType.EXECUTIVE,
        "executive_summary": SummaryType.EXECUTIVE,
        "section_wise": SummaryType.SECTION_WISE,
        "sectionwise": SummaryType.SECTION_WISE,
    }

    if cleaned_type not in aliases:
        supported = ", ".join(
            item.value for item in SummaryType
        )

        raise ValueError(
            f"Unsupported summary type: {summary_type}. "
            f"Supported types: {supported}."
        )

    return aliases[cleaned_type]


# =========================================================
# Progress callback helpers
# =========================================================

def emit_progress(
    callback: Optional[ProgressCallback],
    value: float,
    message: str,
) -> None:
    """
    Safely emit progress information.

    Compatible with Streamlit progress integration.
    """

    if callback is None:
        return

    normalized_value = max(
        0.0,
        min(float(value), 1.0),
    )

    try:
        callback(
            normalized_value,
            clean_text(message),
        )

    except Exception as error:
        LOGGER.warning(
            "Progress callback failed: %s",
            error,
        )


def create_streamlit_progress_callback(
    progress_bar: Any,
    status_container: Any = None,
) -> ProgressCallback:
    """
    Create a callback for Streamlit progress components.

    Example
    -------
    progress_bar = st.progress(0)
    status_text = st.empty()

    callback = create_streamlit_progress_callback(
        progress_bar,
        status_text,
    )
    """

    def callback(
        value: float,
        message: str,
    ) -> None:
        percentage = int(
            max(0.0, min(value, 1.0)) * 100
        )

        try:
            progress_bar.progress(
                percentage
            )
        except Exception:
            try:
                progress_bar.progress(
                    value
                )
            except Exception:
                pass

        if status_container is not None:
            try:
                status_container.info(
                    message
                )
            except Exception:
                try:
                    status_container.write(
                        message
                    )
                except Exception:
                    pass

    return callback


# =========================================================
# Model cache
# =========================================================

@lru_cache(maxsize=3)
def load_tokenizer(
    model_name: str,
) -> Any:
    """
    Load and cache a tokenizer.
    """

    LOGGER.info(
        "Loading tokenizer: %s",
        model_name,
    )

    return AutoTokenizer.from_pretrained(
        model_name
    )


@lru_cache(maxsize=3)
def load_model(
    model_name: str,
    device_type: str,
) -> Any:
    """
    Load and cache a sequence-to-sequence model.

    The device type is included in the cache key to prevent
    a CPU-loaded model from being reused incorrectly on GPU.
    """

    LOGGER.info(
        "Loading model: %s on %s",
        model_name,
        device_type,
    )

    model_kwargs: dict[str, Any] = {}

    if device_type == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        **model_kwargs,
    )

    if device_type == "cuda":
        model = model.to(
            detect_device()["torch_device"]
        )

    elif device_type == "mps":
        model = model.to(
            torch.device("mps")
        )

    else:
        model = model.to(
            torch.device("cpu")
        )

    model.eval()

    return model


@lru_cache(maxsize=3)
def load_summarization_pipeline(
    model_key: SummarizationModel,
) -> Pipeline:
    """
    Load and cache a Hugging Face pipeline.
    """

    normalized_model = normalize_model_key(
        model_key
    )

    configuration = MODEL_CONFIGURATIONS[
        normalized_model
    ]

    device_info = detect_device()

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    model = load_model(
        configuration.model_name,
        device_info["device_type"],
    )

    pipeline_device = (
        device_info["pipeline_device"]
        if device_info["device_type"] == "cuda"
        else -1
    )

    LOGGER.info(
        "Creating %s pipeline for %s",
        configuration.task,
        configuration.model_name,
    )

    return pipeline(
        task=configuration.task,
        model=model,
        tokenizer=tokenizer,
        device=pipeline_device,
    )


def clear_model_cache() -> None:
    """
    Clear cached tokenizers, models and pipelines.

    Useful when:
    - Switching between large models
    - Releasing GPU memory
    - Recovering from an out-of-memory error
    """

    load_summarization_pipeline.cache_clear()
    load_model.cache_clear()
    load_tokenizer.cache_clear()

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    LOGGER.info(
        "Summarization model cache cleared."
    )


# =========================================================
# Model-information helpers
# =========================================================

def get_model_configuration(
    model: str | SummarizationModel,
) -> ModelConfiguration:
    """
    Return the configuration for a supported model.
    """

    model_key = normalize_model_key(
        model
    )

    return MODEL_CONFIGURATIONS[
        model_key
    ]


def get_available_models() -> list[dict[str, Any]]:
    """
    Return all supported model details.
    """

    models: list[dict[str, Any]] = []

    for model_key, configuration in (
        MODEL_CONFIGURATIONS.items()
    ):
        models.append(
            {
                "key": model_key.value,
                "model_name": (
                    configuration.model_name
                ),
                "task": configuration.task,
                "max_input_tokens": (
                    configuration.max_input_tokens
                ),
                "default_max_output_tokens": (
                    configuration
                    .default_max_output_tokens
                ),
                "default_min_output_tokens": (
                    configuration
                    .default_min_output_tokens
                ),
                "supports_instruction_prompt": (
                    configuration
                    .supports_instruction_prompt
                ),
                "description": (
                    configuration.description
                ),
            }
        )

    return models


def get_model_status() -> dict[str, Any]:
    """
    Return runtime and cache status.
    """

    device_info = detect_device()

    return {
        "device_type": device_info["device_type"],
        "device_name": device_info["device_name"],
        "gpu_available": (
            device_info["gpu_available"]
        ),
        "cuda_version": (
            torch.version.cuda
            if torch.cuda.is_available()
            else None
        ),
        "torch_version": torch.__version__,
        "pipeline_cache": (
            load_summarization_pipeline.cache_info()
            ._asdict()
        ),
        "model_cache": (
            load_model.cache_info()._asdict()
        ),
        "tokenizer_cache": (
            load_tokenizer.cache_info()._asdict()
        ),
    }


# =========================================================
# Token utilities
# =========================================================

def count_tokens(
    text: str,
    model: str | SummarizationModel = (
        SummarizationModel.BART
    ),
) -> int:
    """
    Count the approximate number of tokens for a model.
    """

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return 0

    configuration = get_model_configuration(
        model
    )

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    encoded = tokenizer(
        cleaned_text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    return len(
        encoded["input_ids"]
    )


def truncate_to_token_limit(
    text: str,
    model: str | SummarizationModel,
    max_tokens: Optional[int] = None,
) -> str:
    """
    Truncate text safely using the selected model tokenizer.
    """

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return ""

    configuration = get_model_configuration(
        model
    )

    token_limit = (
        max_tokens
        if max_tokens is not None
        else configuration.max_input_tokens
    )

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    encoded = tokenizer(
        cleaned_text,
        add_special_tokens=True,
        truncation=True,
        max_length=token_limit,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    decoded = tokenizer.decode(
        encoded["input_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    return clean_text(decoded)


def split_text_into_token_chunks(
    text: str,
    model: str | SummarizationModel,
    max_tokens: Optional[int] = None,
    overlap_tokens: int = 80,
) -> list[str]:
    """
    Split long text into overlapping token chunks.
    """

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return []

    configuration = get_model_configuration(
        model
    )

    token_limit = (
        max_tokens
        if max_tokens is not None
        else configuration.max_input_tokens
    )

    if token_limit <= 0:
        raise ValueError(
            "max_tokens must be greater than zero."
        )

    if overlap_tokens < 0:
        raise ValueError(
            "overlap_tokens cannot be negative."
        )

    if overlap_tokens >= token_limit:
        raise ValueError(
            "overlap_tokens must be smaller than max_tokens."
        )

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    token_ids = tokenizer.encode(
        cleaned_text,
        add_special_tokens=False,
    )

    if len(token_ids) <= token_limit:
        return [cleaned_text]

    chunks: list[str] = []
    start_index = 0
    step_size = token_limit - overlap_tokens

    while start_index < len(token_ids):
        end_index = min(
            start_index + token_limit,
            len(token_ids),
        )

        chunk_token_ids = token_ids[
            start_index:end_index
        ]

        chunk_text = tokenizer.decode(
            chunk_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        chunk_text = clean_text(
            chunk_text
        )

        if chunk_text:
            chunks.append(
                chunk_text
            )

        if end_index >= len(token_ids):
            break

        start_index += step_size

    return chunks


# =========================================================
# Output-length helpers
# =========================================================

def resolve_generation_lengths(
    settings: SummarizationSettings,
) -> tuple[int, int]:
    """
    Resolve minimum and maximum output lengths.
    """

    configuration = get_model_configuration(
        settings.model
    )

    maximum_length = (
        settings.max_length
        if settings.max_length is not None
        else configuration.default_max_output_tokens
    )

    minimum_length = (
        settings.min_length
        if settings.min_length is not None
        else configuration.default_min_output_tokens
    )

    minimum_length = min(
        minimum_length,
        max(1, maximum_length - 1),
    )

    return (
        minimum_length,
        maximum_length,
    )


def calculate_compression_ratio(
    input_text: str,
    output_text: str,
) -> float:
    """
    Calculate summary-to-source word compression ratio.
    """

    input_words = len(
        clean_text(input_text).split()
    )

    output_words = len(
        clean_text(output_text).split()
    )

    if input_words == 0:
        return 0.0

    return round(
        output_words / input_words,
        4,
    )


# =========================================================
# Input validation
# =========================================================

def validate_summarization_input(
    text: str,
    settings: SummarizationSettings,
) -> str:
    """
    Validate input before summarization.
    """

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError(
            "Input text cannot be empty."
        )

    if len(cleaned_text.split()) < 10:
        raise ValueError(
            "Input text is too short to summarize. "
            "Provide at least 10 words."
        )

    settings.validate()

    normalize_model_key(
        settings.model
    )

    normalize_summary_type(
        settings.summary_type
    )

    return cleaned_text
# =========================================================
# Prompt templates
# =========================================================

SUMMARY_PROMPTS: dict[SummaryType, str] = {
    SummaryType.STANDARD: (
        "Summarize the following research text clearly and accurately. "
        "Preserve the main objective, methodology, important results, "
        "and conclusion. Do not add information that is not present in "
        "the source text.\n\n"
        "Research text:\n{text}\n\n"
        "Summary:"
    ),

    SummaryType.BULLET_POINTS: (
        "Convert the following research text into concise bullet points. "
        "Include the research objective, methods, important observations, "
        "results, limitations, and conclusion when available. "
        "Use clear and independent bullet points. Do not invent facts.\n\n"
        "Research text:\n{text}\n\n"
        "Bullet-point summary:"
    ),

    SummaryType.KEY_FINDINGS: (
        "Extract the most important findings from the following research "
        "text. Focus on measurable results, major observations, discovered "
        "relationships, comparisons, and practical implications. "
        "Do not include unsupported information.\n\n"
        "Research text:\n{text}\n\n"
        "Key findings:"
    ),

    SummaryType.SHORT_NOTES: (
        "Create short study notes from the following research text. "
        "Use short headings and compact explanations. Include important "
        "definitions, methods, results, and conclusions. Keep the notes "
        "easy to revise and understand.\n\n"
        "Research text:\n{text}\n\n"
        "Short notes:"
    ),

    SummaryType.ABSTRACT: (
        "Write a professional research abstract based only on the following "
        "text. Include background, objective, methodology, key results, and "
        "conclusion in one coherent paragraph. Do not add missing facts.\n\n"
        "Research text:\n{text}\n\n"
        "Abstract:"
    ),

    SummaryType.CONCLUSION: (
        "Write a research-paper conclusion based only on the following text. "
        "Summarize the main outcome, importance, implications, limitations, "
        "and possible future work when they are supported by the source. "
        "Do not introduce new evidence.\n\n"
        "Research text:\n{text}\n\n"
        "Conclusion:"
    ),

    SummaryType.EXECUTIVE: (
        "Create an executive summary of the following research text. "
        "Explain the research problem, approach, major findings, practical "
        "importance, risks or limitations, and recommended next steps. "
        "Use clear professional language.\n\n"
        "Research text:\n{text}\n\n"
        "Executive summary:"
    ),

    SummaryType.SECTION_WISE: (
        "Create a section-wise summary of the following research text. "
        "Use suitable headings such as Background, Objective, Methodology, "
        "Results, Discussion, Limitations, and Conclusion. Include only "
        "sections supported by the text.\n\n"
        "Research text:\n{text}\n\n"
        "Section-wise summary:"
    ),
}


# =========================================================
# Prompt-building helpers
# =========================================================

def get_summary_prompt_template(
    summary_type: str | SummaryType,
) -> str:
    """
    Return the instruction prompt template for a summary type.
    """

    normalized_type = normalize_summary_type(
        summary_type
    )

    try:
        return SUMMARY_PROMPTS[
            normalized_type
        ]

    except KeyError as error:
        raise ValueError(
            f"No prompt template is configured for "
            f"summary type: {normalized_type.value}"
        ) from error


def build_instruction_prompt(
    text: str,
    summary_type: str | SummaryType,
) -> str:
    """
    Build a complete instruction prompt.

    This is primarily used with FLAN-T5 because it supports
    instruction-following prompts.
    """

    cleaned_text = clean_text(
        text
    )

    if not cleaned_text:
        raise ValueError(
            "Cannot build a prompt from empty text."
        )

    template = get_summary_prompt_template(
        summary_type
    )

    return template.format(
        text=cleaned_text
    )


def build_chunk_prompt(
    text: str,
    summary_type: str | SummaryType,
    chunk_number: int,
    total_chunks: int,
) -> str:
    """
    Build an instruction prompt for one document chunk.
    """

    cleaned_text = clean_text(
        text
    )

    if not cleaned_text:
        raise ValueError(
            "Chunk text cannot be empty."
        )

    if chunk_number < 1:
        raise ValueError(
            "chunk_number must be at least 1."
        )

    if total_chunks < 1:
        raise ValueError(
            "total_chunks must be at least 1."
        )

    if chunk_number > total_chunks:
        raise ValueError(
            "chunk_number cannot exceed total_chunks."
        )

    base_prompt = build_instruction_prompt(
        cleaned_text,
        summary_type,
    )

    return (
        f"You are processing section {chunk_number} "
        f"of {total_chunks} from a longer research document.\n\n"
        f"{base_prompt}\n\n"
        "Summarize only this section while preserving details "
        "that may be important when combined with other sections."
    )


def build_combination_prompt(
    chunk_summaries: list[str],
    summary_type: str | SummaryType,
) -> str:
    """
    Build a prompt for combining multiple chunk summaries.
    """

    cleaned_summaries = [
        clean_text(summary)
        for summary in chunk_summaries
        if clean_text(summary)
    ]

    if not cleaned_summaries:
        raise ValueError(
            "At least one chunk summary is required."
        )

    combined_text = "\n\n".join(
        f"Section {index} summary:\n{summary}"
        for index, summary in enumerate(
            cleaned_summaries,
            start=1,
        )
    )

    normalized_type = normalize_summary_type(
        summary_type
    )

    instructions = {
        SummaryType.STANDARD: (
            "Combine the section summaries into one coherent research "
            "summary. Remove repeated information and preserve the main "
            "objective, methodology, findings, and conclusion."
        ),

        SummaryType.BULLET_POINTS: (
            "Combine the section summaries into a clean bullet-point "
            "summary. Remove duplicate points and group related findings."
        ),

        SummaryType.KEY_FINDINGS: (
            "Combine the section summaries into a list of the most "
            "important research findings. Remove duplicates and retain "
            "specific results and implications."
        ),

        SummaryType.SHORT_NOTES: (
            "Combine the section summaries into concise study notes with "
            "clear headings and short explanations."
        ),

        SummaryType.ABSTRACT: (
            "Combine the section summaries into one professional abstract "
            "covering background, objective, methodology, results, and "
            "conclusion."
        ),

        SummaryType.CONCLUSION: (
            "Use the section summaries to write one coherent research "
            "conclusion. Include the main outcome, significance, limitations, "
            "and future work only where supported."
        ),

        SummaryType.EXECUTIVE: (
            "Combine the section summaries into one professional executive "
            "summary containing the problem, approach, main findings, "
            "importance, limitations, and recommended next steps."
        ),

        SummaryType.SECTION_WISE: (
            "Combine the section summaries into a structured summary using "
            "appropriate research headings. Remove duplicated content."
        ),
    }

    instruction = instructions[
        normalized_type
    ]

    return (
        f"{instruction}\n\n"
        "Do not add information that is not present in the section "
        "summaries.\n\n"
        f"{combined_text}\n\n"
        "Final combined output:"
    )


# =========================================================
# Output-format helpers
# =========================================================

def remove_generation_prefixes(
    text: str,
) -> str:
    """
    Remove common model-generated prefixes.
    """

    cleaned = clean_text(
        text
    )

    prefixes = [
        "summary:",
        "final summary:",
        "research summary:",
        "bullet-point summary:",
        "bullet point summary:",
        "key findings:",
        "short notes:",
        "abstract:",
        "conclusion:",
        "executive summary:",
        "section-wise summary:",
        "section wise summary:",
        "final combined output:",
    ]

    lowered = cleaned.lower()

    for prefix in prefixes:
        if lowered.startswith(prefix):
            cleaned = cleaned[
                len(prefix):
            ].strip()
            break

    return cleaned


def normalize_bullet_points(
    text: str,
) -> str:
    """
    Convert generated bullet content into consistent Markdown bullets.
    """

    cleaned = remove_generation_prefixes(
        text
    )

    if not cleaned:
        return ""

    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]

    if len(lines) <= 1:
        sentence_parts = re.split(
            r"(?<=[.!?])\s+",
            cleaned,
        )

        lines = [
            sentence.strip()
            for sentence in sentence_parts
            if sentence.strip()
        ]

    normalized_lines: list[str] = []

    for line in lines:
        line = re.sub(
            r"^\s*(?:[-*•▪◦]|\d+[.)])\s*",
            "",
            line,
        ).strip()

        if not line:
            continue

        normalized_lines.append(
            f"- {line}"
        )

    return "\n".join(
        normalized_lines
    )


def normalize_short_notes(
    text: str,
) -> str:
    """
    Normalize short notes while retaining headings and bullets.
    """

    cleaned = remove_generation_prefixes(
        text
    )

    if not cleaned:
        return ""

    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]

    formatted_lines: list[str] = []

    for line in lines:
        if re.match(
            r"^[A-Za-z][A-Za-z\s/&-]{2,40}:$",
            line,
        ):
            heading = line.rstrip(
                ":"
            )
            formatted_lines.append(
                f"### {heading}"
            )
            continue

        if line.startswith(
            ("-", "*", "•")
        ):
            bullet_text = re.sub(
                r"^[-*•]\s*",
                "",
                line,
            )
            formatted_lines.append(
                f"- {bullet_text}"
            )
            continue

        formatted_lines.append(
            line
        )

    return "\n".join(
        formatted_lines
    )


def normalize_section_wise_summary(
    text: str,
) -> str:
    """
    Format common section headings as Markdown headings.
    """

    cleaned = remove_generation_prefixes(
        text
    )

    if not cleaned:
        return ""

    heading_names = {
        "background",
        "introduction",
        "objective",
        "objectives",
        "research objective",
        "method",
        "methods",
        "methodology",
        "results",
        "findings",
        "key findings",
        "discussion",
        "limitations",
        "implications",
        "future work",
        "recommendations",
        "conclusion",
    }

    output_lines: list[str] = []

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        normalized_line = line.lower().rstrip(
            ":"
        ).strip()

        if normalized_line in heading_names:
            heading = line.rstrip(
                ":"
            ).strip()

            output_lines.append(
                f"### {heading.title()}"
            )
            continue

        heading_match = re.match(
            r"^([A-Za-z][A-Za-z\s/&-]{2,40}):\s*(.*)$",
            line,
        )

        if heading_match:
            heading = heading_match.group(
                1
            ).strip()

            content = heading_match.group(
                2
            ).strip()

            if heading.lower() in heading_names:
                output_lines.append(
                    f"### {heading.title()}"
                )

                if content:
                    output_lines.append(
                        content
                    )

                continue

        output_lines.append(
            line
        )

    return "\n\n".join(
        output_lines
    )


def format_generated_output(
    text: str,
    summary_type: str | SummaryType,
) -> str:
    """
    Apply output formatting based on the requested summary type.
    """

    normalized_type = normalize_summary_type(
        summary_type
    )

    cleaned = remove_generation_prefixes(
        text
    )

    if not cleaned:
        return ""

    if normalized_type in {
        SummaryType.BULLET_POINTS,
        SummaryType.KEY_FINDINGS,
    }:
        return normalize_bullet_points(
            cleaned
        )

    if normalized_type == SummaryType.SHORT_NOTES:
        return normalize_short_notes(
            cleaned
        )

    if normalized_type == SummaryType.SECTION_WISE:
        return normalize_section_wise_summary(
            cleaned
        )

    return clean_text(
        cleaned
    )


# =========================================================
# Generation-parameter helpers
# =========================================================

def build_generation_parameters(
    settings: SummarizationSettings,
    input_token_count: Optional[int] = None,
) -> dict[str, Any]:
    """
    Build model-generation parameters from runtime settings.
    """

    settings.validate()

    minimum_length, maximum_length = (
        resolve_generation_lengths(
            settings
        )
    )

    if input_token_count is not None:
        safe_maximum = max(
            20,
            min(
                maximum_length,
                max(
                    20,
                    int(input_token_count * 0.65),
                ),
            ),
        )

        maximum_length = safe_maximum

        minimum_length = min(
            minimum_length,
            max(
                1,
                maximum_length - 1,
            ),
        )

    parameters: dict[str, Any] = {
        "max_length": maximum_length,
        "min_length": minimum_length,
        "num_beams": settings.num_beams,
        "length_penalty": settings.length_penalty,
        "repetition_penalty": (
            settings.repetition_penalty
        ),
        "no_repeat_ngram_size": (
            settings.no_repeat_ngram_size
        ),
        "do_sample": settings.do_sample,
        "early_stopping": True,
    }

    if settings.do_sample:
        parameters.update(
            {
                "temperature": settings.temperature,
                "top_p": settings.top_p,
            }
        )

    return parameters


def sanitize_generation_parameters(
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """
    Remove invalid or unsupported empty parameter values.
    """

    cleaned_parameters: dict[str, Any] = {}

    for key, value in parameters.items():
        if value is None:
            continue

        if key in {
            "max_length",
            "min_length",
            "num_beams",
            "no_repeat_ngram_size",
        }:
            value = int(
                value
            )

        if key in {
            "length_penalty",
            "repetition_penalty",
            "temperature",
            "top_p",
        }:
            value = float(
                value
            )

        cleaned_parameters[
            key
        ] = value

    maximum_length = cleaned_parameters.get(
        "max_length"
    )

    minimum_length = cleaned_parameters.get(
        "min_length"
    )

    if (
        maximum_length is not None
        and minimum_length is not None
        and minimum_length >= maximum_length
    ):
        cleaned_parameters[
            "min_length"
        ] = max(
            1,
            maximum_length - 1,
        )

    return cleaned_parameters


# =========================================================
# Pipeline output extraction
# =========================================================

def extract_generated_text(
    pipeline_output: Any,
) -> str:
    """
    Extract generated text from different Hugging Face
    pipeline output formats.
    """

    if pipeline_output is None:
        return ""

    if isinstance(
        pipeline_output,
        str,
    ):
        return clean_text(
            pipeline_output
        )

    if isinstance(
        pipeline_output,
        dict,
    ):
        possible_keys = [
            "summary_text",
            "generated_text",
            "text",
        ]

        for key in possible_keys:
            if key in pipeline_output:
                return clean_text(
                    pipeline_output[key]
                )

        return ""

    if isinstance(
        pipeline_output,
        list,
    ):
        if not pipeline_output:
            return ""

        first_item = pipeline_output[
            0
        ]

        return extract_generated_text(
            first_item
        )

    return clean_text(
        pipeline_output
    )


# =========================================================
# Low-level tokenizer generation
# =========================================================

def generate_with_model(
    input_text: str,
    model_key: str | SummarizationModel,
    generation_parameters: dict[str, Any],
) -> str:
    """
    Generate text directly using the tokenizer and model.

    This is used as a fallback when the Hugging Face pipeline
    encounters a task-specific error.
    """

    normalized_model = normalize_model_key(
        model_key
    )

    configuration = get_model_configuration(
        normalized_model
    )

    device_info = detect_device()

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    model = load_model(
        configuration.model_name,
        device_info["device_type"],
    )

    encoded = tokenizer(
        clean_text(input_text),
        return_tensors="pt",
        truncation=True,
        max_length=configuration.max_input_tokens,
        padding=False,
    )

    encoded = {
        key: value.to(
            device_info["torch_device"]
        )
        for key, value in encoded.items()
    }

    safe_parameters = sanitize_generation_parameters(
        generation_parameters
    )

    with torch.inference_mode():
        generated_tokens = model.generate(
            **encoded,
            **safe_parameters,
        )

    decoded = tokenizer.decode(
        generated_tokens[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    return clean_text(
        decoded
    )


# =========================================================
# Generic pipeline generation
# =========================================================

def run_generation_pipeline(
    input_text: str,
    model_key: str | SummarizationModel,
    settings: SummarizationSettings,
) -> str:
    """
    Run generation using the cached Hugging Face pipeline.

    If pipeline generation fails, direct model generation is used.
    """

    normalized_model = normalize_model_key(
        model_key
    )

    configuration = get_model_configuration(
        normalized_model
    )

    cleaned_input = clean_text(
        input_text
    )

    if not cleaned_input:
        raise ValueError(
            "Generation input cannot be empty."
        )

    tokenizer = load_tokenizer(
        configuration.model_name
    )

    input_tokens = tokenizer.encode(
        cleaned_input,
        add_special_tokens=True,
        truncation=True,
        max_length=configuration.max_input_tokens,
    )

    generation_parameters = build_generation_parameters(
        settings=settings,
        input_token_count=len(
            input_tokens
        ),
    )

    generation_parameters = sanitize_generation_parameters(
        generation_parameters
    )

    try:
        generator = load_summarization_pipeline(
            normalized_model
        )

        output = generator(
            cleaned_input,
            **generation_parameters,
        )

        generated_text = extract_generated_text(
            output
        )

        if not generated_text:
            raise RuntimeError(
                "The pipeline returned an empty result."
            )

        return generated_text

    except Exception as pipeline_error:
        LOGGER.warning(
            "Pipeline generation failed for %s: %s. "
            "Trying direct model generation.",
            normalized_model.value,
            pipeline_error,
        )

        try:
            generated_text = generate_with_model(
                input_text=cleaned_input,
                model_key=normalized_model,
                generation_parameters=(
                    generation_parameters
                ),
            )

            if not generated_text:
                raise RuntimeError(
                    "Direct generation returned an empty result."
                )

            return generated_text

        except Exception as direct_error:
            LOGGER.exception(
                "Direct model generation failed for %s.",
                normalized_model.value,
            )

            raise RuntimeError(
                f"Summarization failed using "
                f"{configuration.model_name}. "
                f"Pipeline error: {pipeline_error}. "
                f"Direct-generation error: {direct_error}"
            ) from direct_error


# =========================================================
# Model-input preparation
# =========================================================

def prepare_model_input(
    text: str,
    model: str | SummarizationModel,
    summary_type: str | SummaryType,
) -> str:
    """
    Prepare text according to the selected model.

    FLAN-T5 receives an instruction prompt.
    BART and Pegasus receive source text directly.
    """

    cleaned_text = clean_text(
        text
    )

    if not cleaned_text:
        raise ValueError(
            "Model input text cannot be empty."
        )

    normalized_model = normalize_model_key(
        model
    )

    configuration = get_model_configuration(
        normalized_model
    )

    if configuration.supports_instruction_prompt:
        prepared_text = build_instruction_prompt(
            cleaned_text,
            summary_type,
        )

    else:
        prepared_text = cleaned_text

    return truncate_to_token_limit(
        prepared_text,
        normalized_model,
        max_tokens=configuration.max_input_tokens,
    )


def prepare_chunk_model_input(
    text: str,
    model: str | SummarizationModel,
    summary_type: str | SummaryType,
    chunk_number: int,
    total_chunks: int,
) -> str:
    """
    Prepare one chunk for model generation.
    """

    normalized_model = normalize_model_key(
        model
    )

    configuration = get_model_configuration(
        normalized_model
    )

    if configuration.supports_instruction_prompt:
        prepared_text = build_chunk_prompt(
            text=text,
            summary_type=summary_type,
            chunk_number=chunk_number,
            total_chunks=total_chunks,
        )

    else:
        prepared_text = clean_text(
            text
        )

    return truncate_to_token_limit(
        prepared_text,
        normalized_model,
        max_tokens=configuration.max_input_tokens,
    )


def prepare_combination_model_input(
    summaries: list[str],
    model: str | SummarizationModel,
    summary_type: str | SummaryType,
) -> str:
    """
    Prepare multiple summaries for final combination.
    """

    normalized_model = normalize_model_key(
        model
    )

    configuration = get_model_configuration(
        normalized_model
    )

    combined_text = build_combination_prompt(
        chunk_summaries=summaries,
        summary_type=summary_type,
    )

    if not configuration.supports_instruction_prompt:
        combined_text = "\n\n".join(
            clean_text(summary)
            for summary in summaries
            if clean_text(summary)
        )

    return truncate_to_token_limit(
        combined_text,
        normalized_model,
        max_tokens=configuration.max_input_tokens,
    )


# =========================================================
# Single-pass generation helper
# =========================================================

def generate_single_summary(
    text: str,
    settings: SummarizationSettings,
    progress_callback: Optional[
        ProgressCallback
    ] = None,
) -> str:
    """
    Generate one summary from text that fits within
    the model input limit.
    """

    cleaned_text = validate_summarization_input(
        text,
        settings,
    )

    normalized_model = normalize_model_key(
        settings.model
    )

    normalized_type = normalize_summary_type(
        settings.summary_type
    )

    emit_progress(
        progress_callback,
        0.10,
        "Preparing the summarization input...",
    )

    prepared_input = prepare_model_input(
        text=cleaned_text,
        model=normalized_model,
        summary_type=normalized_type,
    )

    emit_progress(
        progress_callback,
        0.35,
        (
            f"Generating summary with "
            f"{normalized_model.value.upper()}..."
        ),
    )

    generated_text = run_generation_pipeline(
        input_text=prepared_input,
        model_key=normalized_model,
        settings=settings,
    )

    emit_progress(
        progress_callback,
        0.85,
        "Formatting the generated summary...",
    )

    formatted_output = format_generated_output(
        generated_text,
        normalized_type,
    )

    if not formatted_output:
        raise RuntimeError(
            "The model generated an empty summary."
        )

    emit_progress(
        progress_callback,
        1.0,
        "Summary generated successfully.",
    )

    return formatted_output
