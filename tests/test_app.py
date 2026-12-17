"""Automated tests for Flask routes, model management, error handling, and live inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import nbformat
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as flask_app  # noqa: E402
from models.model_loader import ModelLoadError, ModelManager  # noqa: E402
from services.inference import (  # noqa: E402
    DEFAULT_BERT_INPUT,
    DEFAULT_GPT2_PROMPT,
    DEFAULT_SWAP_BERT_SENTENCE,
    DEFAULT_SWAP_GPT2_SENTENCE,
    DEFAULT_T5_SUMMARIZATION,
    DEFAULT_T5_TRANSLATION,
)


@pytest.fixture()
def client():
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_index_renders_all_required_sections(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    for expected in [
        "1. Project Introduction",
        "google-bert/bert-base-uncased",
        "openai-community/gpt2",
        "google-t5/t5-small",
        "5. Swap Test",
        "6. Architectural Comparison Table",
        "7. Key Takeaways and Conclusion",
        "Bidirectional self-attention",
        "Causal self-attention",
        "Encoder bidirectional + decoder causal self-attention and cross-attention",
    ]:
        assert expected in html


def test_status_endpoint_never_exposes_secret_token(client, monkeypatch):
    monkeypatch.setenv("HF_API_TOKEN", "hf_super_secret_do_not_leak")
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["hf_token_configured"] is True
    assert "hf_super_secret_do_not_leak" not in res.get_data(as_text=True)


def test_validation_errors(client):
    res = client.post("/api/bert", json={"text": "No mask token here"})
    assert res.status_code == 400
    assert "[MASK]" in res.get_json()["error"]

    res_multi = client.post("/api/bert", json={"text": "[MASK] and [MASK]"})
    assert res_multi.status_code == 400

    res_gpt = client.post("/api/gpt2", json={"prompt": "   "})
    assert res_gpt.status_code == 400

    res_swap2 = client.post("/api/swap/gpt2-infill", json={"sentence": "No blank marker here."})
    assert res_swap2.status_code == 400

    res_t5 = client.post("/api/t5", json={"task": "translation", "text": ""})
    assert res_t5.status_code == 400


def test_api_mode_without_token_returns_clear_error(client, monkeypatch):
    monkeypatch.setenv("HF_API_TOKEN", "")
    res = client.post("/api/bert", json={"text": DEFAULT_BERT_INPUT, "mode": "api"})
    assert res.status_code == 400
    assert "HF_API_TOKEN" in res.get_json()["error"]


def test_model_manager_lazy_cache_and_eviction():
    mgr = ModelManager(max_cached_models=1)
    assert mgr.get_status()["loaded_keys"] == []

    with patch.object(ModelManager, "_build_pipeline", side_effect=lambda t, m: f"pipe:{m}") as mock_build:
        p1 = mgr.get_pipeline("bert")
        assert p1 == "pipe:google-bert/bert-base-uncased"
        assert mgr.get_pipeline("bert") == p1
        assert mock_build.call_count == 1

        # Loading gpt2 must evict bert when max_cached_models=1
        p2 = mgr.get_pipeline("gpt2")
        assert p2 == "pipe:openai-community/gpt2"
        status = mgr.get_status()
        assert status["loaded_keys"] == ["gpt2"]
        assert status["models"]["bert"]["state"] == "not_loaded"
        assert status["models"]["gpt2"]["state"] == "loaded"


def test_model_manager_error_categories():
    mgr = ModelManager(max_cached_models=1)

    with patch.object(ModelManager, "_build_pipeline", side_effect=MemoryError("oom")):
        with pytest.raises(ModelLoadError) as exc_info:
            mgr.get_pipeline("bert")
        assert exc_info.value.category == "insufficient_ram"

    with patch.object(ModelManager, "_build_pipeline", side_effect=OSError("offline")):
        with pytest.raises(ModelLoadError) as exc_info:
            mgr.get_pipeline("gpt2")
        assert exc_info.value.category == "download_or_network"


def test_notebook_structure_valid():
    nb_path = PROJECT_ROOT / "notebooks" / "three_model_families.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 5
    assert len(md_cells) >= 6


def test_live_end_to_end_models_and_swap_tests(client):
    """Run real Hugging Face inference across all endpoints on CPU."""
    os.environ["MAX_CACHED_MODELS"] = "1"

    # 1. BERT fill-mask
    bert_res = client.post("/api/bert", json={"text": DEFAULT_BERT_INPUT, "top_k": 5, "mode": "local"})
    assert bert_res.status_code == 200, bert_res.get_data(as_text=True)
    bert_json = bert_res.get_json()
    assert bert_json["inference_source"] == "Local CPU"
    assert len(bert_json["predictions"]) == 5
    assert bert_json["predictions"][0]["token"].lower() == "paris"

    # 2. GPT-2 deterministic generation
    gpt2_res = client.post(
        "/api/gpt2",
        json={"prompt": DEFAULT_GPT2_PROMPT, "max_new_tokens": 20, "mode": "local"},
    )
    assert gpt2_res.status_code == 200, gpt2_res.get_data(as_text=True)
    gpt2_json = gpt2_res.get_json()
    assert gpt2_json["settings"]["do_sample"] is False
    assert len(gpt2_json["continuation"].strip()) > 0
    assert gpt2_json["full_text"].startswith(DEFAULT_GPT2_PROMPT)

    # 3. T5 translation & summarization
    t5_trans_res = client.post(
        "/api/t5",
        json={"task": "translation", "text": DEFAULT_T5_TRANSLATION, "mode": "local"},
    )
    assert t5_trans_res.status_code == 200, t5_trans_res.get_data(as_text=True)
    t5_trans_json = t5_trans_res.get_json()
    assert len(t5_trans_json["output"].strip()) > 0

    t5_sum_res = client.post(
        "/api/t5",
        json={"task": "summarization", "text": DEFAULT_T5_SUMMARIZATION, "mode": "local"},
    )
    assert t5_sum_res.status_code == 200, t5_sum_res.get_data(as_text=True)
    t5_sum_json = t5_sum_res.get_json()
    assert len(t5_sum_json["output"].strip()) > 0

    # 4. Swap Test 1 & Swap Test 2
    swap1_res = client.post(
        "/api/swap/bert-continue",
        json={"sentence": DEFAULT_SWAP_BERT_SENTENCE, "mode": "local"},
    )
    assert swap1_res.status_code == 200, swap1_res.get_data(as_text=True)
    swap1_json = swap1_res.get_json()
    assert len(swap1_json["predictions"]) == 5
    assert "why_unsuitable" in swap1_json

    swap2_res = client.post(
        "/api/swap/gpt2-infill",
        json={"sentence": DEFAULT_SWAP_GPT2_SENTENCE, "max_new_tokens": 12, "mode": "local"},
    )
    assert swap2_res.status_code == 200, swap2_res.get_data(as_text=True)
    swap2_json = swap2_res.get_json()
    assert swap2_json["prefix_sent_to_gpt2"] == "The Eiffel Tower in"
    assert swap2_json["ignored_right_context"] == "attracts millions of visitors every year."
    assert len(swap2_json["continuation"].strip()) > 0
