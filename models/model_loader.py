"""Lazy, memory-safe Hugging Face model loader for CPU-first execution."""

from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "bert": {
        "model_id": "google-bert/bert-base-uncased",
        "task": "fill-mask",
        "family": "Encoder",
        "label": "BERT (bert-base-uncased)",
    },
    "gpt2": {
        "model_id": "openai-community/gpt2",
        "task": "text-generation",
        "family": "Decoder",
        "label": "GPT-2 (gpt2)",
    },
    "t5": {
        "model_id": "google-t5/t5-small",
        "task": "text2text-generation",
        "family": "Encoder-Decoder",
        "label": "T5 (t5-small)",
    },
    "flan-t5": {
        "model_id": "google/flan-t5-small",
        "task": "text2text-generation",
        "family": "Encoder-Decoder (Instruction-Tuned Comparison)",
        "label": "Flan-T5 (flan-t5-small)",
    },
}


class ModelLoadError(RuntimeError):
    """Raised when a local model cannot be loaded."""

    def __init__(self, message: str, category: str = "load_error") -> None:
        super().__init__(message)
        self.category = category


@dataclass
class ModelStatus:
    key: str
    model_id: str
    task: str
    family: str
    label: str
    state: str = "not_loaded"  # not_loaded | loading | loaded | error
    error: Optional[str] = None
    load_seconds: Optional[float] = None
    last_used: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "model_id": self.model_id,
            "task": self.task,
            "family": self.family,
            "label": self.label,
            "state": self.state,
            "error": self.error,
            "load_seconds": self.load_seconds,
            "last_used": self.last_used,
        }


class ModelManager:
    """Thread-safe lazy loader with bounded in-memory LRU caching."""

    def __init__(self, max_cached_models: Optional[int] = None) -> None:
        env_limit = os.getenv("MAX_CACHED_MODELS", "1")
        try:
            parsed_limit = int(env_limit)
        except ValueError:
            parsed_limit = 1
        self.max_cached_models = max(1, min(4, max_cached_models or parsed_limit))

        self._lock = threading.RLock()
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._statuses: Dict[str, ModelStatus] = {
            key: ModelStatus(
                key=key,
                model_id=meta["model_id"],
                task=meta["task"],
                family=meta["family"],
                label=meta["label"],
            )
            for key, meta in MODEL_REGISTRY.items()
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_cached_models": self.max_cached_models,
                "loaded_keys": list(self._cache.keys()),
                "models": {k: s.to_dict() for k, s in self._statuses.items()},
            }

    def unload_all(self) -> None:
        """Evict all cached models from memory and run garbage collection."""
        with self._lock:
            for key in list(self._cache.keys()):
                self._evict_key(key)
            gc.collect()

    def _evict_key(self, key: str) -> None:
        self._cache.pop(key, None)
        if key in self._statuses and self._statuses[key].state == "loaded":
            self._statuses[key].state = "not_loaded"

    def _evict_if_needed(self, incoming_key: str) -> None:
        while len(self._cache) >= self.max_cached_models:
            oldest_key, _ = next(iter(self._cache.items()))
            if oldest_key == incoming_key:
                break
            self._evict_key(oldest_key)
        gc.collect()

    def get_pipeline(self, model_key: str) -> Any:
        """Return a cached pipeline or load it lazily on CPU."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key '{model_key}'. Expected one of {list(MODEL_REGISTRY)}.")

        meta = MODEL_REGISTRY[model_key]
        with self._lock:
            if model_key in self._cache:
                self._cache.move_to_end(model_key)
                self._statuses[model_key].last_used = time.time()
                return self._cache[model_key]

            self._evict_if_needed(model_key)
            status = self._statuses[model_key]
            status.state = "loading"
            status.error = None

        start_time = time.perf_counter()
        try:
            pipe = self._build_pipeline(meta["task"], meta["model_id"])
        except MemoryError as exc:
            self.unload_all()
            msg = (
                f"Insufficient RAM while loading {meta['model_id']}. "
                "Close other memory-heavy applications, keep MAX_CACHED_MODELS=1, "
                "or configure HF_API_TOKEN in .env for Inference API fallback."
            )
            with self._lock:
                status.state = "error"
                status.error = msg
            raise ModelLoadError(msg, category="insufficient_ram") from exc
        except (ImportError, ModuleNotFoundError) as exc:
            msg = (
                f"Missing Python dependency required for {meta['model_id']}: {exc}. "
                "Run 'pip install -r requirements.txt' inside your virtual environment."
            )
            with self._lock:
                status.state = "error"
                status.error = msg
            raise ModelLoadError(msg, category="missing_dependency") from exc
        except OSError as exc:
            msg = (
                f"Failed to download or load '{meta['model_id']}' ({exc}). "
                "Check your internet connection on first run so Hugging Face can cache the weights, "
                "or configure HF_API_TOKEN in .env for optional API fallback."
            )
            with self._lock:
                status.state = "error"
                status.error = msg
            raise ModelLoadError(msg, category="download_or_network") from exc
        except Exception as exc:
            lower = str(exc).lower()
            if "memory" in lower or "alloc" in lower:
                self.unload_all()
                category = "insufficient_ram"
                msg = (
                    f"Memory allocation failed while loading {meta['model_id']}: {exc}. "
                    "Ensure MAX_CACHED_MODELS=1 and free system RAM."
                )
            elif "connection" in lower or "timeout" in lower or "network" in lower or "http" in lower:
                category = "download_or_network"
                msg = f"Network error loading {meta['model_id']}: {exc}"
            else:
                category = "load_error"
                msg = f"Unexpected error loading {meta['model_id']}: {exc}"
            with self._lock:
                status.state = "error"
                status.error = msg
            raise ModelLoadError(msg, category=category) from exc

        elapsed = round(time.perf_counter() - start_time, 2)
        with self._lock:
            self._cache[model_key] = pipe
            status.state = "loaded"
            status.error = None
            status.load_seconds = elapsed
            status.last_used = time.time()
            return pipe

    @staticmethod
    def _build_pipeline(task: str, model_id: str) -> Any:
        import torch  # noqa: F401
        from transformers import pipeline

        # Force CPU-first execution (device=-1). Hugging Face disk cache handles weight reuse.
        return pipeline(
            task=task,
            model=model_id,
            device=-1,
        )


_default_manager: Optional[ModelManager] = None
_manager_lock = threading.Lock()


def get_model_manager() -> ModelManager:
    global _default_manager
    with _manager_lock:
        if _default_manager is None:
            _default_manager = ModelManager()
        return _default_manager
