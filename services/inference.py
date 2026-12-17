"""Shared inference logic for BERT, GPT-2, T5, Swap Tests, and optional HF API fallback."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from models.model_loader import MODEL_REGISTRY, ModelLoadError, ModelManager, get_model_manager

DEFAULT_BERT_INPUT = "The capital of France is [MASK]."
DEFAULT_GPT2_PROMPT = "The capital of France is"
DEFAULT_T5_TRANSLATION = "translate English to French: How are you today?"
DEFAULT_T5_SUMMARIZATION = (
    "summarize: Renewable energy technologies such as solar panels and wind turbines have become "
    "significantly more affordable over the past decade. Governments and research institutions are "
    "investing heavily in grid-scale batteries to store surplus electricity when demand is low. "
    "These storage systems help balance intermittent generation and keep power grids stable during "
    "cloudy or calm weather. As a result, clean electricity is steadily replacing fossil fuels in "
    "many regional power networks around the world."
)
DEFAULT_SWAP_BERT_SENTENCE = "Modern hospitals rely on machine learning models to [MASK]."
DEFAULT_SWAP_GPT2_SENTENCE = "The Eiffel Tower in [BLANK] attracts millions of visitors every year."

COMPARISON_TABLE = [
    {
        "feature": "Example",
        "encoder": "BERT",
        "decoder": "GPT-2",
        "encoder_decoder": "T5",
    },
    {
        "feature": "Attention",
        "encoder": "Bidirectional self-attention",
        "decoder": "Causal self-attention",
        "encoder_decoder": "Encoder bidirectional + decoder causal self-attention and cross-attention",
    },
    {
        "feature": "Main strength",
        "encoder": "Understanding",
        "decoder": "Generation",
        "encoder_decoder": "Transformation",
    },
    {
        "feature": "Applications",
        "encoder": "Classification, search",
        "decoder": "Chatbots, writing",
        "encoder_decoder": "Translation, summarization",
    },
]

HF_INFERENCE_BASE_URL = os.getenv(
    "HF_API_BASE_URL",
    "https://router.huggingface.co/hf-inference/models",
).rstrip("/")


class InferenceError(RuntimeError):
    """Raised when both primary and fallback inference fail or inputs are invalid."""

    def __init__(self, message: str, status_code: int = 500, category: str = "inference_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.category = category


def get_hf_token() -> str:
    return os.getenv("HF_API_TOKEN", "").strip()


def get_default_execution_mode() -> str:
    mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
    return mode if mode in {"local", "auto", "api"} else "local"


def _resolve_execution_mode(requested_mode: Optional[str]) -> str:
    if requested_mode:
        cleaned = requested_mode.strip().lower()
        if cleaned in {"local", "auto", "api"}:
            return cleaned
    return get_default_execution_mode()


def _call_hf_inference_api(model_id: str, payload: Dict[str, Any], timeout: int = 30) -> Any:
    token = get_hf_token()
    if not token:
        raise InferenceError(
            "Hugging Face Inference API fallback requested, but HF_API_TOKEN is not configured in .env. "
            "Run in local CPU mode instead or add a valid token to .env.",
            status_code=400,
            category="missing_api_token",
        )

    url = f"{HF_INFERENCE_BASE_URL}/{model_id}"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise InferenceError(
            f"Hugging Face Inference API request failed ({exc}). "
            "Verify your network connection or switch back to local CPU execution.",
            status_code=502,
            category="api_network_error",
        ) from exc

    if response.status_code >= 400:
        detail = response.text[:300]
        raise InferenceError(
            f"Hugging Face Inference API returned HTTP {response.status_code} for {model_id}: {detail}. "
            "Local CPU execution remains available without an API token.",
            status_code=502,
            category="api_http_error",
        )

    try:
        return response.json()
    except ValueError as exc:
        raise InferenceError(
            f"Hugging Face Inference API returned invalid JSON for {model_id}.",
            status_code=502,
            category="api_invalid_response",
        ) from exc


def _run_with_fallback(
    model_key: str,
    local_fn,
    api_payload: Dict[str, Any],
    api_parser,
    requested_mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Tuple[Any, str, float]:
    """Execute inference locally on CPU, with optional explicit HF API fallback."""
    mode = _resolve_execution_mode(requested_mode)
    mgr = manager or get_model_manager()
    model_id = MODEL_REGISTRY[model_key]["model_id"]

    if mode == "api":
        t0 = time.perf_counter()
        raw = _call_hf_inference_api(model_id, api_payload)
        return api_parser(raw), "Hugging Face Inference API", round(time.perf_counter() - t0, 3)

    try:
        t0 = time.perf_counter()
        pipe = mgr.get_pipeline(model_key)
        result = local_fn(pipe)
        return result, "Local CPU", round(time.perf_counter() - t0, 3)
    except ModelLoadError as local_err:
        if mode == "auto" and get_hf_token():
            t0 = time.perf_counter()
            raw = _call_hf_inference_api(model_id, api_payload)
            return (
                api_parser(raw),
                f"Hugging Face Inference API (fallback after local error: {local_err.category})",
                round(time.perf_counter() - t0, 3),
            )
        raise InferenceError(str(local_err), status_code=500, category=local_err.category) from local_err
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(f"Inference failed for {model_id}: {exc}", status_code=500) from exc


def run_bert_fill_mask(
    text: str = DEFAULT_BERT_INPUT,
    top_k: int = 5,
    mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Dict[str, Any]:
    """Run BERT masked language modeling on text containing a single [MASK] token."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise InferenceError("Please enter an input sentence containing [MASK].", status_code=400, category="validation")
    if "[MASK]" not in cleaned:
        raise InferenceError(
            "BERT fill-mask requires the exact [MASK] token in the input sentence (e.g., 'The capital of France is [MASK].').",
            status_code=400,
            category="validation",
        )
    if cleaned.count("[MASK]") > 1:
        raise InferenceError(
            "Please include only one [MASK] token so predictions can be ranked unambiguously.",
            status_code=400,
            category="validation",
        )

    k = max(1, min(10, int(top_k)))

    def local_fn(pipe: Any) -> List[Dict[str, Any]]:
        outputs = pipe(cleaned, top_k=k)
        return [
            {
                "rank": idx + 1,
                "token": str(item.get("token_str", "")).strip(),
                "score": float(item["score"]),
                "probability_pct": round(float(item["score"]) * 100.0, 2),
                "sequence": str(item.get("sequence", "")),
            }
            for idx, item in enumerate(outputs)
        ]

    def api_parser(raw: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            raise InferenceError(f"Unexpected fill-mask API response format: {raw}", status_code=502)
        return [
            {
                "rank": idx + 1,
                "token": str(item.get("token_str", "")).strip(),
                "score": float(item["score"]),
                "probability_pct": round(float(item["score"]) * 100.0, 2),
                "sequence": str(item.get("sequence", "")),
            }
            for idx, item in enumerate(raw[:k])
        ]

    predictions, source, elapsed = _run_with_fallback(
        model_key="bert",
        local_fn=local_fn,
        api_payload={"inputs": cleaned},
        api_parser=api_parser,
        requested_mode=mode,
        manager=manager,
    )

    return {
        "model_key": "bert",
        "model_id": MODEL_REGISTRY["bert"]["model_id"],
        "pipeline": "fill-mask",
        "input": cleaned,
        "top_k": k,
        "predictions": predictions,
        "inference_source": source,
        "latency_seconds": elapsed,
        "explanation": (
            "BERT is an Encoder-only Transformer trained with Masked Language Modeling (MLM). "
            "Using bidirectional self-attention, it reads both the words before [MASK] and the words "
            "(and punctuation) after [MASK] simultaneously to score the most likely missing token."
        ),
    }


def run_gpt2_generation(
    prompt: str = DEFAULT_GPT2_PROMPT,
    max_new_tokens: int = 25,
    mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Dict[str, Any]:
    """Run deterministic GPT-2 left-to-right text generation."""
    cleaned = (prompt or "").rstrip()
    if not cleaned:
        raise InferenceError("Please enter a non-empty prompt for GPT-2.", status_code=400, category="validation")

    tokens_limit = max(5, min(80, int(max_new_tokens)))
    settings = {
        "do_sample": False,
        "max_new_tokens": tokens_limit,
        "num_beams": 1,
        "pad_token_id": 50256,
        "eos_token_id": 50256,
    }

    def local_fn(pipe: Any) -> Dict[str, Any]:
        eos_id = getattr(pipe.tokenizer, "eos_token_id", 50256)
        settings["pad_token_id"] = eos_id
        settings["eos_token_id"] = eos_id
        outputs = pipe(
            cleaned,
            max_new_tokens=tokens_limit,
            do_sample=False,
            pad_token_id=eos_id,
            eos_token_id=eos_id,
            return_full_text=True,
        )
        full_text = str(outputs[0]["generated_text"])
        continuation = full_text[len(cleaned):] if full_text.startswith(cleaned) else full_text
        return {"full_text": full_text, "continuation": continuation}

    def api_parser(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, list) or not raw:
            raise InferenceError(f"Unexpected text-generation API response: {raw}", status_code=502)
        full_text = str(raw[0].get("generated_text", ""))
        continuation = full_text[len(cleaned):] if full_text.startswith(cleaned) else full_text
        return {"full_text": full_text, "continuation": continuation}

    output, source, elapsed = _run_with_fallback(
        model_key="gpt2",
        local_fn=local_fn,
        api_payload={
            "inputs": cleaned,
            "parameters": {
                "max_new_tokens": tokens_limit,
                "do_sample": False,
                "return_full_text": True,
            },
        },
        api_parser=api_parser,
        requested_mode=mode,
        manager=manager,
    )

    return {
        "model_key": "gpt2",
        "model_id": MODEL_REGISTRY["gpt2"]["model_id"],
        "pipeline": "text-generation",
        "prompt": cleaned,
        "continuation": output["continuation"],
        "full_text": output["full_text"],
        "settings": settings,
        "inference_source": source,
        "latency_seconds": elapsed,
        "explanation": (
            "GPT-2 is a Decoder-only Transformer using causal (masked) self-attention. "
            "Each token can only attend to tokens to its left, allowing autoregressive next-token generation. "
            "Greedy decoding (do_sample=False) makes output reproducible, though factual accuracy is not guaranteed."
        ),
    }


def _normalize_t5_input(text: str, task: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise InferenceError("Please enter input text for T5.", status_code=400, category="validation")

    lower = cleaned.lower()
    if task == "translation":
        if not lower.startswith("translate "):
            return f"translate English to French: {cleaned}"
        return cleaned
    if task == "summarization":
        if not lower.startswith("summarize:"):
            return f"summarize: {cleaned}"
        return cleaned
    raise InferenceError(f"Unsupported T5 task '{task}'. Expected 'translation' or 'summarization'.", status_code=400)


def run_t5_transform(
    text: str,
    task: str = "translation",
    max_new_tokens: int = 80,
    include_flan_comparison: bool = False,
    mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Dict[str, Any]:
    """Run T5 text-to-text transformation (translation or summarization)."""
    formatted_input = _normalize_t5_input(text, task)
    tokens_limit = max(16, min(150, int(max_new_tokens)))

    def _run_single(model_key: str) -> Tuple[str, str, float]:
        def local_fn(pipe: Any) -> str:
            outputs = pipe(
                formatted_input,
                max_new_tokens=tokens_limit,
                do_sample=False,
            )
            return str(outputs[0]["generated_text"])

        def api_parser(raw: Any) -> str:
            if not isinstance(raw, list) or not raw:
                raise InferenceError(f"Unexpected text2text API response: {raw}", status_code=502)
            return str(raw[0].get("generated_text", ""))

        return _run_with_fallback(
            model_key=model_key,
            local_fn=local_fn,
            api_payload={
                "inputs": formatted_input,
                "parameters": {"max_new_tokens": tokens_limit, "do_sample": False},
            },
            api_parser=api_parser,
            requested_mode=mode,
            manager=manager,
        )

    generated_text, source, elapsed = _run_single("t5")

    result: Dict[str, Any] = {
        "model_key": "t5",
        "model_id": MODEL_REGISTRY["t5"]["model_id"],
        "pipeline": "text2text-generation",
        "task": task,
        "input": formatted_input,
        "output": generated_text,
        "settings": {"do_sample": False, "max_new_tokens": tokens_limit},
        "inference_source": source,
        "latency_seconds": elapsed,
        "explanation": (
            "T5 is an Encoder-Decoder Transformer. Its encoder reads the entire prefixed input bidirectionally "
            "into contextual representations, and its causal decoder attends to those representations via "
            "cross-attention to generate the transformed output sequence."
        ),
        "limitations": (
            "google-t5/t5-small (60M parameters) was pre-trained on web text with task prefixes rather than "
            "modern instruction tuning. Without task-specific fine-tuning, translations or summaries may be "
            "short, literal, incomplete, or miss nuances."
        ),
    }

    if include_flan_comparison:
        flan_text, flan_source, flan_elapsed = _run_single("flan-t5")
        result["flan_comparison"] = {
            "model_key": "flan-t5",
            "model_id": MODEL_REGISTRY["flan-t5"]["model_id"],
            "output": flan_text,
            "inference_source": flan_source,
            "latency_seconds": flan_elapsed,
            "note": (
                "Explicitly labelled comparison using google/flan-t5-small (instruction-tuned variant of T5-small). "
                "Shown separately without replacing the required google-t5/t5-small output."
            ),
        }

    return result


def run_swap_test_1(
    sentence: str = DEFAULT_SWAP_BERT_SENTENCE,
    top_k: int = 5,
    mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Dict[str, Any]:
    """Swap Test 1: Use BERT (encoder) as a sentence continuer via a trailing [MASK]."""
    cleaned = (sentence or "").strip()
    if not cleaned:
        cleaned = DEFAULT_SWAP_BERT_SENTENCE
    if "[MASK]" not in cleaned:
        cleaned = f"{cleaned.rstrip('.')} [MASK]."

    bert_result = run_bert_fill_mask(cleaned, top_k=top_k, mode=mode, manager=manager)
    return {
        "test_name": "Swap Test 1: BERT as a Sentence Continuer",
        "model_id": bert_result["model_id"],
        "input": bert_result["input"],
        "predictions": bert_result["predictions"],
        "inference_source": bert_result["inference_source"],
        "latency_seconds": bert_result["latency_seconds"],
        "why_unsuitable": (
            "BERT only fills a fixed [MASK] slot with a single subword token (and predicts probabilities over "
            "one position at a time). It does not have a causal autoregressive decoding loop to generate open-ended "
            "multi-sentence continuations of arbitrary length."
        ),
    }


def run_swap_test_2(
    sentence_with_blank: str = DEFAULT_SWAP_GPT2_SENTENCE,
    max_new_tokens: int = 12,
    mode: Optional[str] = None,
    manager: Optional[ModelManager] = None,
) -> Dict[str, Any]:
    """Swap Test 2: Use GPT-2 (decoder) on a middle-blank sentence using only the left prefix."""
    cleaned = (sentence_with_blank or "").strip()
    if not cleaned:
        raise InferenceError(
            "Please enter a sentence containing [BLANK] (or ___) in the middle.",
            status_code=400,
            category="validation",
        )

    marker = "[BLANK]" if "[BLANK]" in cleaned else ("___" if "___" in cleaned else None)
    if marker is None:
        raise InferenceError(
            "Please mark the missing middle portion with [BLANK] or ___ so the left prefix and right context can be separated.",
            status_code=400,
            category="validation",
        )

    prefix_raw, suffix_raw = cleaned.split(marker, 1)
    prefix = prefix_raw.strip()
    suffix = suffix_raw.strip()
    if not prefix:
        raise InferenceError(
            "Please provide non-empty text before [BLANK] so GPT-2 has a left-hand prompt.",
            status_code=400,
            category="validation",
        )

    gpt2_result = run_gpt2_generation(
        prompt=prefix,
        max_new_tokens=max_new_tokens,
        mode=mode,
        manager=manager,
    )
    return {
        "test_name": "Swap Test 2: GPT-2 as a Middle-Blank Predictor",
        "model_id": gpt2_result["model_id"],
        "original_sentence": cleaned,
        "prefix_sent_to_gpt2": prefix,
        "ignored_right_context": suffix,
        "continuation": gpt2_result["continuation"],
        "full_text": gpt2_result["full_text"],
        "settings": gpt2_result["settings"],
        "inference_source": gpt2_result["inference_source"],
        "latency_seconds": gpt2_result["latency_seconds"],
        "why_unsuitable": (
            "Standard GPT-2 text-generation only conditions on tokens to the left of the blank (the prefix). "
            "Because causal self-attention cannot look ahead at the ignored right-hand context, GPT-2 keeps "
            "generating forward instead of performing true bidirectional infilling that fits seamlessly before the suffix."
        ),
    }
