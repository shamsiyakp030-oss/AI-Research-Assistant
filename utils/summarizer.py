"""Production-ready multi-model summarization utilities."""
from __future__ import annotations

import gc
import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

ProgressCallback = Callable[[float, str], None]


class SummarizationModel(str, Enum):
    BART = "bart"
    FLAN_T5 = "flan-t5"
    PEGASUS = "pegasus"


class SummaryType(str, Enum):
    STANDARD = "standard"
    BULLET_POINTS = "bullet_points"
    KEY_FINDINGS = "key_findings"
    SHORT_NOTES = "short_notes"
    ABSTRACT = "abstract"
    CONCLUSION = "conclusion"
    EXECUTIVE = "executive"
    SECTION_WISE = "section_wise"


@dataclass(frozen=True)
class ModelConfiguration:
    key: SummarizationModel
    model_name: str
    max_input_tokens: int
    default_max_output_tokens: int
    default_min_output_tokens: int
    instruction_model: bool
    description: str


MODEL_CONFIGURATIONS = {
    SummarizationModel.BART: ModelConfiguration(SummarizationModel.BART, "facebook/bart-large-cnn", 1024, 180, 45, False, "High-quality research summarization."),
    SummarizationModel.FLAN_T5: ModelConfiguration(SummarizationModel.FLAN_T5, "google/flan-t5-base", 512, 220, 35, True, "Instruction-following structured summarization."),
    SummarizationModel.PEGASUS: ModelConfiguration(SummarizationModel.PEGASUS, "google/pegasus-xsum", 512, 120, 25, False, "Concise abstractive summarization."),
}


@dataclass
class SummarizationSettings:
    model: SummarizationModel | str = SummarizationModel.BART
    summary_type: SummaryType | str = SummaryType.STANDARD
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    num_beams: int = 4
    length_penalty: float = 1.0
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 3
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 0.95
    chunk_overlap_tokens: int = 64
    combine_chunk_summaries: bool = True
    max_chunks: Optional[int] = None

    def validate(self) -> None:
        self.model = normalize_model_key(self.model)
        self.summary_type = normalize_summary_type(self.summary_type)
        if self.max_length is not None and self.max_length <= 0:
            raise ValueError("max_length must be greater than zero.")
        if self.min_length is not None and self.min_length < 0:
            raise ValueError("min_length cannot be negative.")
        if self.max_length is not None and self.min_length is not None and self.min_length >= self.max_length:
            raise ValueError("min_length must be smaller than max_length.")
        if self.num_beams < 1:
            raise ValueError("num_beams must be at least 1.")
        if self.length_penalty <= 0 or self.repetition_penalty <= 0:
            raise ValueError("penalties must be greater than zero.")
        if self.no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative.")
        if self.temperature <= 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid temperature or top_p value.")
        if self.chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens cannot be negative.")
        if self.max_chunks is not None and self.max_chunks < 1:
            raise ValueError("max_chunks must be at least 1.")


@dataclass
class SummarizationResult:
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
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SUMMARY_PROMPTS = {
    SummaryType.STANDARD: "Summarize the following research text accurately. Preserve the objective, methodology, important results, and conclusion. Do not invent information.\n\nText:\n{text}\n\nSummary:",
    SummaryType.BULLET_POINTS: "Convert the following research text into concise bullet points covering objective, methods, results, limitations, and conclusion where available.\n\nText:\n{text}\n\nBullet-point summary:",
    SummaryType.KEY_FINDINGS: "Extract the most important findings from the following research text. Focus on measurable results, major observations, comparisons, and implications.\n\nText:\n{text}\n\nKey findings:",
    SummaryType.SHORT_NOTES: "Create short study notes from the following research text using brief headings and compact explanations.\n\nText:\n{text}\n\nShort notes:",
    SummaryType.ABSTRACT: "Write a professional research abstract based only on the following text. Include background, objective, methodology, key results, and conclusion.\n\nText:\n{text}\n\nAbstract:",
    SummaryType.CONCLUSION: "Write a research-paper conclusion based only on the following text. Summarize outcome, importance, implications, limitations, and future work where supported.\n\nText:\n{text}\n\nConclusion:",
    SummaryType.EXECUTIVE: "Create an executive summary explaining the problem, approach, findings, importance, risks or limitations, and next steps.\n\nText:\n{text}\n\nExecutive summary:",
    SummaryType.SECTION_WISE: "Create a section-wise summary using headings such as Background, Objective, Methodology, Results, Discussion, Limitations, and Conclusion where supported.\n\nText:\n{text}\n\nSection-wise summary:",
}


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    value = str(text).replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_model_key(model: SummarizationModel | str) -> SummarizationModel:
    if isinstance(model, SummarizationModel):
        return model
    value = clean_text(model).lower().replace("_", "-")
    aliases = {
        "bart": SummarizationModel.BART,
        "bart-large-cnn": SummarizationModel.BART,
        "facebook/bart-large-cnn": SummarizationModel.BART,
        "flan": SummarizationModel.FLAN_T5,
        "flan-t5": SummarizationModel.FLAN_T5,
        "google/flan-t5-base": SummarizationModel.FLAN_T5,
        "pegasus": SummarizationModel.PEGASUS,
        "pegasus-xsum": SummarizationModel.PEGASUS,
        "google/pegasus-xsum": SummarizationModel.PEGASUS,
    }
    if value not in aliases:
        raise ValueError(f"Unsupported summarization model: {model}.")
    return aliases[value]


def normalize_summary_type(summary_type: SummaryType | str) -> SummaryType:
    if isinstance(summary_type, SummaryType):
        return summary_type
    value = clean_text(summary_type).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "summary": SummaryType.STANDARD,
        "standard": SummaryType.STANDARD,
        "bullet": SummaryType.BULLET_POINTS,
        "bullets": SummaryType.BULLET_POINTS,
        "bullet_points": SummaryType.BULLET_POINTS,
        "findings": SummaryType.KEY_FINDINGS,
        "key_findings": SummaryType.KEY_FINDINGS,
        "notes": SummaryType.SHORT_NOTES,
        "short_notes": SummaryType.SHORT_NOTES,
        "abstract": SummaryType.ABSTRACT,
        "conclusion": SummaryType.CONCLUSION,
        "executive": SummaryType.EXECUTIVE,
        "executive_summary": SummaryType.EXECUTIVE,
        "section_wise": SummaryType.SECTION_WISE,
        "sectionwise": SummaryType.SECTION_WISE,
    }
    if value not in aliases:
        raise ValueError(f"Unsupported summary type: {summary_type}.")
    return aliases[value]


def detect_device() -> dict[str, Any]:
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        return {"device_type": "cuda", "torch_device": torch.device(f"cuda:{index}"), "device_name": torch.cuda.get_device_name(index), "gpu_available": True}
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {"device_type": "mps", "torch_device": torch.device("mps"), "device_name": "Apple MPS", "gpu_available": True}
    return {"device_type": "cpu", "torch_device": torch.device("cpu"), "device_name": "CPU", "gpu_available": False}


def get_device_label() -> str:
    info = detect_device()
    return f"{info['device_type'].upper()} — {info['device_name']}"


def emit_progress(callback: Optional[ProgressCallback], value: float, message: str) -> None:
    if callback is None:
        return
    try:
        callback(max(0.0, min(float(value), 1.0)), clean_text(message))
    except Exception as exc:
        LOGGER.warning("Progress callback failed: %s", exc)


def create_streamlit_progress_callback(progress_bar: Any, status_container: Any = None) -> ProgressCallback:
    def callback(value: float, message: str) -> None:
        percentage = int(max(0.0, min(value, 1.0)) * 100)
        try:
            progress_bar.progress(percentage)
        except Exception:
            progress_bar.progress(value)
        if status_container is not None:
            try:
                status_container.info(message)
            except Exception:
                status_container.write(message)
    return callback


@lru_cache(maxsize=3)
def load_tokenizer(model_name: str) -> Any:
    LOGGER.info("Loading tokenizer: %s", model_name)
    return AutoTokenizer.from_pretrained(model_name)


@lru_cache(maxsize=3)
def load_model(model_name: str, device_type: str) -> Any:
    LOGGER.info("Loading model: %s on %s", model_name, device_type)
    kwargs: dict[str, Any] = {}
    if device_type == "cuda":
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kwargs)
    model.to(detect_device()["torch_device"])
    model.eval()
    return model


def clear_model_cache() -> None:
    load_model.cache_clear()
    load_tokenizer.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_model_configuration(model: SummarizationModel | str) -> ModelConfiguration:
    return MODEL_CONFIGURATIONS[normalize_model_key(model)]


def get_available_models() -> list[dict[str, Any]]:
    return [{"key": key.value, **asdict(config)} for key, config in MODEL_CONFIGURATIONS.items()]


def get_model_status() -> dict[str, Any]:
    device = detect_device()
    return {"device_type": device["device_type"], "device_name": device["device_name"], "gpu_available": device["gpu_available"], "torch_version": torch.__version__, "cuda_version": torch.version.cuda if torch.cuda.is_available() else None, "model_cache": load_model.cache_info()._asdict(), "tokenizer_cache": load_tokenizer.cache_info()._asdict()}


def count_tokens(text: str, model: SummarizationModel | str = SummarizationModel.BART) -> int:
    value = clean_text(text)
    if not value:
        return 0
    config = get_model_configuration(model)
    tokenizer = load_tokenizer(config.model_name)
    return len(tokenizer(value, add_special_tokens=True, truncation=False, return_attention_mask=False)["input_ids"])


def truncate_to_token_limit(text: str, model: SummarizationModel | str, max_tokens: Optional[int] = None) -> str:
    value = clean_text(text)
    if not value:
        return ""
    config = get_model_configuration(model)
    tokenizer = load_tokenizer(config.model_name)
    encoded = tokenizer(value, add_special_tokens=True, truncation=True, max_length=max_tokens or config.max_input_tokens, return_attention_mask=False)
    return clean_text(tokenizer.decode(encoded["input_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=True))


def split_text_into_token_chunks(text: str, model: SummarizationModel | str, max_tokens: Optional[int] = None, overlap_tokens: int = 64) -> list[str]:
    value = clean_text(text)
    if not value:
        return []
    config = get_model_configuration(model)
    token_limit = max_tokens or config.max_input_tokens
    if overlap_tokens < 0 or overlap_tokens >= token_limit:
        raise ValueError("overlap_tokens must be between 0 and max_tokens - 1.")
    tokenizer = load_tokenizer(config.model_name)
    token_ids = tokenizer.encode(value, add_special_tokens=False)
    if len(token_ids) <= token_limit:
        return [value]
    chunks, step = [], token_limit - overlap_tokens
    for start in range(0, len(token_ids), step):
        chunk = clean_text(tokenizer.decode(token_ids[start:start + token_limit], skip_special_tokens=True, clean_up_tokenization_spaces=True))
        if chunk:
            chunks.append(chunk)
        if start + token_limit >= len(token_ids):
            break
    return chunks


def build_instruction_prompt(text: str, summary_type: SummaryType | str) -> str:
    value = clean_text(text)
    if not value:
        raise ValueError("Cannot build a prompt from empty text.")
    return SUMMARY_PROMPTS[normalize_summary_type(summary_type)].format(text=value)


def build_combination_prompt(summaries: list[str], summary_type: SummaryType | str) -> str:
    cleaned = [clean_text(item) for item in summaries if clean_text(item)]
    if not cleaned:
        raise ValueError("At least one chunk summary is required.")
    combined = "\n\n".join(f"Section {i} summary:\n{s}" for i, s in enumerate(cleaned, 1))
    instruction = {
        SummaryType.STANDARD: "Combine these section summaries into one coherent summary.",
        SummaryType.BULLET_POINTS: "Combine these summaries into concise, non-duplicated bullet points.",
        SummaryType.KEY_FINDINGS: "Combine these summaries into a focused list of key findings.",
        SummaryType.SHORT_NOTES: "Combine these summaries into compact study notes with headings.",
        SummaryType.ABSTRACT: "Combine these summaries into one professional research abstract.",
        SummaryType.CONCLUSION: "Use these summaries to write one research conclusion.",
        SummaryType.EXECUTIVE: "Combine these summaries into one executive summary.",
        SummaryType.SECTION_WISE: "Combine these summaries into a structured section-wise summary.",
    }[normalize_summary_type(summary_type)]
    return f"{instruction} Remove repetition and do not add unsupported claims.\n\n{combined}\n\nFinal output:"


def resolve_generation_lengths(settings: SummarizationSettings, input_token_count: int) -> tuple[int, int]:
    config = get_model_configuration(settings.model)
    maximum = settings.max_length or config.default_max_output_tokens
    minimum = settings.min_length or config.default_min_output_tokens
    maximum = min(maximum, max(20, int(input_token_count * 0.7)))
    minimum = min(minimum, max(1, maximum - 1))
    return minimum, maximum


def generate_text(source_text: str, settings: SummarizationSettings) -> str:
    settings.validate()
    config = get_model_configuration(settings.model)
    tokenizer = load_tokenizer(config.model_name)
    device = detect_device()
    model = load_model(config.model_name, device["device_type"])
    value = clean_text(source_text)
    if not value:
        raise ValueError("Generation input cannot be empty.")
    encoded = tokenizer(value, return_tensors="pt", truncation=True, max_length=config.max_input_tokens)
    encoded = {k: v.to(device["torch_device"]) for k, v in encoded.items()}
    min_length, max_length = resolve_generation_lengths(settings, int(encoded["input_ids"].shape[-1]))
    kwargs: dict[str, Any] = {"max_length": max_length, "min_length": min_length, "num_beams": settings.num_beams, "length_penalty": settings.length_penalty, "repetition_penalty": settings.repetition_penalty, "no_repeat_ngram_size": settings.no_repeat_ngram_size, "do_sample": settings.do_sample, "early_stopping": True}
    if settings.do_sample:
        kwargs.update({"temperature": settings.temperature, "top_p": settings.top_p})
    with torch.inference_mode():
        generated = model.generate(**encoded, **kwargs)
    return clean_text(tokenizer.decode(generated[0], skip_special_tokens=True, clean_up_tokenization_spaces=True))


def remove_generation_prefixes(text: str) -> str:
    value = clean_text(text)
    for prefix in ("summary:", "final summary:", "research summary:", "bullet-point summary:", "key findings:", "short notes:", "abstract:", "conclusion:", "executive summary:", "section-wise summary:", "final output:"):
        if value.lower().startswith(prefix):
            return value[len(prefix):].strip()
    return value


def normalize_bullet_points(text: str) -> str:
    value = remove_generation_prefixes(text)
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) <= 1:
        lines = [p.strip() for p in re.split(r"(?<=[.!?])\s+", value) if p.strip()]
    return "\n".join(f"- {re.sub(r'^\s*(?:[-*•▪◦]|\d+[.)])\s*', '', line).strip()}" for line in lines if line.strip())


def normalize_short_notes(text: str) -> str:
    output = []
    for line in [x.strip() for x in remove_generation_prefixes(text).splitlines() if x.strip()]:
        if re.fullmatch(r"[A-Za-z][A-Za-z\s/&-]{2,40}:", line):
            output.append(f"### {line[:-1].strip()}")
        elif line.startswith(("-", "*", "•")):
            output.append(f"- {re.sub(r'^[-*•]\s*', '', line)}")
        else:
            output.append(line)
    return "\n".join(output)


def normalize_section_wise_summary(text: str) -> str:
    headings = {"background", "introduction", "objective", "objectives", "method", "methods", "methodology", "results", "findings", "discussion", "limitations", "implications", "future work", "recommendations", "conclusion"}
    output = []
    for line in [x.strip() for x in remove_generation_prefixes(text).splitlines() if x.strip()]:
        plain = line.lower().rstrip(":").strip()
        if plain in headings:
            output.append(f"### {plain.title()}")
        else:
            match = re.match(r"^([A-Za-z][A-Za-z\s/&-]{2,40}):\s*(.*)$", line)
            if match and match.group(1).lower() in headings:
                output.append(f"### {match.group(1).title()}")
                if match.group(2).strip():
                    output.append(match.group(2).strip())
            else:
                output.append(line)
    return "\n\n".join(output)


def format_generated_output(text: str, summary_type: SummaryType | str) -> str:
    kind = normalize_summary_type(summary_type)
    value = remove_generation_prefixes(text)
    if kind in {SummaryType.BULLET_POINTS, SummaryType.KEY_FINDINGS}:
        return normalize_bullet_points(value)
    if kind == SummaryType.SHORT_NOTES:
        return normalize_short_notes(value)
    if kind == SummaryType.SECTION_WISE:
        return normalize_section_wise_summary(value)
    return clean_text(value)


def validate_summarization_input(text: str, settings: SummarizationSettings) -> str:
    value = clean_text(text)
    if not value:
        raise ValueError("Input text cannot be empty.")
    if len(value.split()) < 10:
        raise ValueError("Input text is too short. Provide at least 10 words.")
    settings.validate()
    return value


def prepare_model_input(text: str, settings: SummarizationSettings) -> str:
    config = get_model_configuration(settings.model)
    value = build_instruction_prompt(text, settings.summary_type) if config.instruction_model else clean_text(text)
    return truncate_to_token_limit(value, settings.model, config.max_input_tokens)


def generate_single_summary(text: str, settings: Optional[SummarizationSettings] = None, progress_callback: Optional[ProgressCallback] = None) -> str:
    runtime = settings or SummarizationSettings()
    value = validate_summarization_input(text, runtime)
    emit_progress(progress_callback, 0.10, "Preparing summarization input...")
    prepared = prepare_model_input(value, runtime)
    emit_progress(progress_callback, 0.45, f"Generating summary with {normalize_model_key(runtime.model).value.upper()}...")
    generated = generate_text(prepared, runtime)
    emit_progress(progress_callback, 0.85, "Formatting summary...")
    formatted = format_generated_output(generated, runtime.summary_type)
    if not formatted:
        raise RuntimeError("The model generated an empty summary.")
    emit_progress(progress_callback, 1.0, "Summary generated successfully.")
    return formatted


def summarize_document(text: str, settings: Optional[SummarizationSettings] = None, progress_callback: Optional[ProgressCallback] = None) -> SummarizationResult:
    runtime = settings or SummarizationSettings()
    value = validate_summarization_input(text, runtime)
    config = get_model_configuration(runtime.model)
    device = detect_device()
    chunks = split_text_into_token_chunks(value, runtime.model, config.max_input_tokens, runtime.chunk_overlap_tokens)
    if runtime.max_chunks is not None:
        chunks = chunks[:runtime.max_chunks]
    chunk_summaries = []
    for index, chunk in enumerate(chunks, 1):
        emit_progress(progress_callback, 0.05 + 0.70 * ((index - 1) / max(1, len(chunks))), f"Summarizing chunk {index} of {len(chunks)}...")
        generated = generate_text(prepare_model_input(chunk, runtime), runtime)
        formatted = format_generated_output(generated, runtime.summary_type)
        if formatted:
            chunk_summaries.append(formatted)
    if not chunk_summaries:
        raise RuntimeError("No summary could be generated from the document.")
    if len(chunk_summaries) == 1:
        final_summary = chunk_summaries[0]
    elif runtime.combine_chunk_summaries:
        emit_progress(progress_callback, 0.80, "Combining chunk summaries...")
        prepared = build_combination_prompt(chunk_summaries, runtime.summary_type) if config.instruction_model else "\n\n".join(chunk_summaries)
        prepared = truncate_to_token_limit(prepared, runtime.model, config.max_input_tokens)
        final_summary = format_generated_output(generate_text(prepared, runtime), runtime.summary_type)
    else:
        final_summary = "\n\n".join(chunk_summaries)
    input_words, output_words = len(value.split()), len(final_summary.split())
    emit_progress(progress_callback, 1.0, "Document summary completed.")
    return SummarizationResult(final_summary, normalize_model_key(runtime.model).value, config.model_name, normalize_summary_type(runtime.summary_type).value, f"{device['device_type']}:{device['device_name']}", input_words, output_words, len(value), len(final_summary), len(chunks), round(output_words / input_words, 4) if input_words else 0.0, {"combined_chunk_summaries": runtime.combine_chunk_summaries, "max_chunks": runtime.max_chunks})


def summarize_text(text: str, model: SummarizationModel | str = SummarizationModel.BART, summary_type: SummaryType | str = SummaryType.STANDARD, max_length: Optional[int] = None, min_length: Optional[int] = None, progress_callback: Optional[ProgressCallback] = None, return_result: bool = False, **generation_options: Any) -> str | SummarizationResult:
    settings = SummarizationSettings(model=model, summary_type=summary_type, max_length=max_length, min_length=min_length, **generation_options)
    result = summarize_document(text, settings, progress_callback)
    return result if return_result else result.summary


def bullet_point_summary(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.BULLET_POINTS, **kwargs))


def extract_key_findings(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.KEY_FINDINGS, **kwargs))


def generate_short_notes(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.SHORT_NOTES, **kwargs))


def summarize_abstract(text: str, model: SummarizationModel | str = SummarizationModel.BART, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.ABSTRACT, **kwargs))


def generate_research_conclusion(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.CONCLUSION, **kwargs))


def generate_executive_summary(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.EXECUTIVE, **kwargs))


def generate_section_wise_summary(text: str, model: SummarizationModel | str = SummarizationModel.FLAN_T5, **kwargs: Any) -> str:
    return str(summarize_text(text, model=model, summary_type=SummaryType.SECTION_WISE, **kwargs))


__all__ = [
    "ModelConfiguration", "SummarizationModel", "SummarizationResult", "SummarizationSettings", "SummaryType",
    "bullet_point_summary", "clear_model_cache", "count_tokens", "create_streamlit_progress_callback",
    "detect_device", "extract_key_findings", "generate_executive_summary", "generate_research_conclusion",
    "generate_section_wise_summary", "generate_short_notes", "get_available_models", "get_device_label",
    "get_model_status", "split_text_into_token_chunks", "summarize_abstract", "summarize_document", "summarize_text",
]
