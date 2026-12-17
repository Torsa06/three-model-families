"""Flask web application for Three Model Families, Three Superpowers."""

from __future__ import annotations

import os
from typing import Any, Dict

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

from models.model_loader import get_model_manager  # noqa: E402
from services.inference import (  # noqa: E402
    COMPARISON_TABLE,
    DEFAULT_BERT_INPUT,
    DEFAULT_GPT2_PROMPT,
    DEFAULT_SWAP_BERT_SENTENCE,
    DEFAULT_SWAP_GPT2_SENTENCE,
    DEFAULT_T5_SUMMARIZATION,
    DEFAULT_T5_TRANSLATION,
    InferenceError,
    get_default_execution_mode,
    get_hf_token,
    run_bert_fill_mask,
    run_gpt2_generation,
    run_swap_test_1,
    run_swap_test_2,
    run_t5_transform,
)

app = Flask(__name__)


def _parse_json_body() -> Dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


@app.errorhandler(InferenceError)
def handle_inference_error(err: InferenceError):
    return jsonify({"error": str(err), "category": err.category}), err.status_code


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        defaults={
            "bert_input": DEFAULT_BERT_INPUT,
            "gpt2_prompt": DEFAULT_GPT2_PROMPT,
            "t5_translation": DEFAULT_T5_TRANSLATION,
            "t5_summarization": DEFAULT_T5_SUMMARIZATION,
            "swap_bert": DEFAULT_SWAP_BERT_SENTENCE,
            "swap_gpt2": DEFAULT_SWAP_GPT2_SENTENCE,
        },
        comparison_table=COMPARISON_TABLE,
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    manager = get_model_manager()
    status = manager.get_status()
    status["execution_mode"] = get_default_execution_mode()
    status["hf_token_configured"] = bool(get_hf_token())
    return jsonify(status)


@app.route("/api/bert", methods=["POST"])
def api_bert():
    data = _parse_json_body()
    text = data.get("text", DEFAULT_BERT_INPUT)
    top_k = data.get("top_k", 5)
    mode = data.get("mode")
    return jsonify(run_bert_fill_mask(text=text, top_k=top_k, mode=mode))


@app.route("/api/gpt2", methods=["POST"])
def api_gpt2():
    data = _parse_json_body()
    prompt = data.get("prompt", DEFAULT_GPT2_PROMPT)
    max_new_tokens = data.get("max_new_tokens", 25)
    mode = data.get("mode")
    return jsonify(run_gpt2_generation(prompt=prompt, max_new_tokens=max_new_tokens, mode=mode))


@app.route("/api/t5", methods=["POST"])
def api_t5():
    data = _parse_json_body()
    task = data.get("task", "translation")
    default_text = DEFAULT_T5_TRANSLATION if task == "translation" else DEFAULT_T5_SUMMARIZATION
    text = data.get("text", default_text)
    max_new_tokens = data.get("max_new_tokens", 80)
    include_flan = bool(data.get("include_flan_comparison", False))
    mode = data.get("mode")
    return jsonify(
        run_t5_transform(
            text=text,
            task=task,
            max_new_tokens=max_new_tokens,
            include_flan_comparison=include_flan,
            mode=mode,
        )
    )


@app.route("/api/swap/bert-continue", methods=["POST"])
def api_swap_bert():
    data = _parse_json_body()
    sentence = data.get("sentence", DEFAULT_SWAP_BERT_SENTENCE)
    top_k = data.get("top_k", 5)
    mode = data.get("mode")
    return jsonify(run_swap_test_1(sentence=sentence, top_k=top_k, mode=mode))


@app.route("/api/swap/gpt2-infill", methods=["POST"])
def api_swap_gpt2():
    data = _parse_json_body()
    sentence = data.get("sentence", DEFAULT_SWAP_GPT2_SENTENCE)
    max_new_tokens = data.get("max_new_tokens", 12)
    mode = data.get("mode")
    return jsonify(run_swap_test_2(sentence_with_blank=sentence, max_new_tokens=max_new_tokens, mode=mode))


@app.route("/api/run-all", methods=["POST"])
def api_run_all():
    data = _parse_json_body()
    mode = data.get("mode")
    include_flan = bool(data.get("include_flan_comparison", False))

    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    tasks = [
        ("bert", lambda: run_bert_fill_mask(data.get("bert_text", DEFAULT_BERT_INPUT), mode=mode)),
        ("gpt2", lambda: run_gpt2_generation(data.get("gpt2_prompt", DEFAULT_GPT2_PROMPT), mode=mode)),
        (
            "t5_translation",
            lambda: run_t5_transform(
                data.get("t5_translation", DEFAULT_T5_TRANSLATION),
                task="translation",
                include_flan_comparison=include_flan,
                mode=mode,
            ),
        ),
        (
            "t5_summarization",
            lambda: run_t5_transform(
                data.get("t5_summarization", DEFAULT_T5_SUMMARIZATION),
                task="summarization",
                include_flan_comparison=include_flan,
                mode=mode,
            ),
        ),
    ]

    for key, fn in tasks:
        try:
            results[key] = fn()
        except InferenceError as err:
            errors[key] = str(err)

    status_code = 200 if results else 500
    return jsonify({"results": results, "errors": errors}), status_code


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
