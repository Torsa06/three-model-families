# Three Model Families, Three Superpowers

An academic Python/Flask and Jupyter Notebook project demonstrating the three Transformer model families using real pretrained Hugging Face checkpoints on CPU:

1. **Encoder (`google-bert/bert-base-uncased`)** &ndash; *Understands context* via bidirectional self-attention (`fill-mask`).
2. **Decoder (`openai-community/gpt2`)** &ndash; *Generates text* autoregressively via causal left-to-right self-attention (`text-generation`).
3. **Encoder-Decoder (`google-t5/t5-small`)** &ndash; *Transforms text* via bidirectional encoding plus causal cross-attention (`text2text-generation`).

Every output in both the web dashboard and the notebook comes from live model inference—never hardcoded or simulated.

---

## Project Structure

```text
.
├── app.py                              # Flask application and JSON API routes
├── requirements.txt                    # Core Python dependencies
├── .env.example                        # Optional HF API fallback and memory settings
├── .gitignore
├── README.md
├── models/
│   ├── __init__.py
│   └── model_loader.py                 # Lazy CPU-first loader with bounded LRU cache
├── services/
│   ├── __init__.py
│   └── inference.py                    # Shared inference pipelines, swap tests, API fallback
├── templates/
│   └── index.html                      # Academic web dashboard
├── static/
│   ├── style.css                       # Responsive academic styling
│   └── script.js                       # Vanilla JS frontend logic
├── notebooks/
│   └── three_model_families.ipynb      # Executable walkthrough notebook
└── tests/
    └── test_app.py                     # Automated unit & integration tests
```

---

## Architecture Explanations

| Feature | Encoder | Decoder | Encoder-Decoder |
|---|---|---|---|
| **Example** | BERT | GPT-2 | T5 |
| **Attention** | Bidirectional self-attention | Causal self-attention | Encoder bidirectional + decoder causal self-attention and cross-attention |
| **Main strength** | Understanding | Generation | Transformation |
| **Applications** | Classification, search | Chatbots, writing | Translation, summarization |

- **Encoder (BERT):** Reads all tokens simultaneously in both directions, ideal for masked-token prediction and representation learning, not open-ended multi-token generation.
- **Decoder (GPT-2):** Applies a triangular causal mask so each token attends only to preceding tokens, making left-to-right text generation natural, while preventing true bidirectional infilling when right-hand context is present.
- **Encoder-Decoder (T5):** Encodes the full prefixed prompt bidirectionally, then decodes the transformed target sequence token by token using cross-attention over the encoder states.

---

## Prerequisites

- **Python:** 3.10 or 3.11+
- **RAM:** Minimum 4 GB free RAM recommended (`MAX_CACHED_MODELS=1` keeps only one model loaded in memory at a time; ~8 GB+ total RAM recommended for smooth OS + Python usage).
- **Disk Space:** ~2 GB free for PyTorch CPU + Transformers + cached Hugging Face weights (~1.2 GB total across the three base models).
- **Internet Access:** Required on the first run to download weights from Hugging Face Hub (cached locally afterwards).

---

## Virtual Environment Setup & Installation

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Installing `torch` from `https://download.pytorch.org/whl/cpu` avoids downloading large CUDA packages when running on CPU.)*

---

## How to Run the Web Application

1. Activate your virtual environment.
2. (Optional) Copy `.env.example` to `.env` if you want to adjust `MAX_CACHED_MODELS` or configure an Inference API token.
3. Start the Flask server:

```powershell
python app.py
```

4. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## How to Run the Jupyter Notebook

With the virtual environment activated:

```powershell
jupyter notebook notebooks/three_model_families.ipynb
```

Or execute it non-interactively from the terminal:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/three_model_families.ipynb
```

The notebook uses the same model IDs, default prompts, and `services/inference.py` logic as the Flask web application.

---

## Model Download and CPU Requirements

- **Lazy loading:** Models are not downloaded or loaded into RAM at startup; each model loads only when its demonstration is executed.
- **Disk & memory caching:** Hugging Face Hub caches downloaded weights locally on disk. In RAM, [`ModelManager`](models/model_loader.py) uses a bounded LRU cache (`MAX_CACHED_MODELS=1` by default) so running all three demos sequentially never loads all models simultaneously on low-RAM systems. If you have ample RAM (16 GB+) and want instant switching, set `MAX_CACHED_MODELS=3` in `.env`.
- **Approximate CPU weight sizes:**
  - `google-bert/bert-base-uncased`: ~440 MB
  - `openai-community/gpt2`: ~500 MB
  - `google-t5/t5-small`: ~242 MB
  - `google/flan-t5-small` *(optional explicit comparison)*: ~310 MB

---

## Optional Hugging Face Inference API Fallback

By default, the application runs strictly in **Local CPU** mode (`INFERENCE_MODE=local`).

If you want to allow fallback to the Hugging Face Inference API (for example, if local RAM is constrained or local weight downloads fail):

1. Copy `.env.example` to `.env`.
2. Add your Hugging Face token:
   ```env
   HF_API_TOKEN=hf_your_token_here
   INFERENCE_MODE=auto
   ```
3. Restart `app.py`.

**Security & transparency:**
- `.env` is listed in `.gitignore` and must never be committed.
- The token is read only on the backend and is never sent to frontend JavaScript.
- Every output panel displays whether the response came from **Local CPU** or **Hugging Face Inference API**.
- If API access is unavailable or unconfigured, the app displays a clear error and preserves local CPU instructions without fabricating outputs.

---

## Expected Demonstrations

1. **BERT (`fill-mask`):** Input `"The capital of France is [MASK]."` returns top 5 token predictions (e.g., `paris` as #1) with probabilities.
2. **GPT-2 (`text-generation`):** Input `"The capital of France is"` produces a deterministic continuation (`do_sample=False`, `pad_token_id=eos_token_id`). Factual accuracy is not guaranteed.
3. **T5 (`text2text-generation`):**
   - *Translation:* `"translate English to French: How are you today?"`
   - *Summarization:* `"summarize: <4–5 sentence paragraph>"`
   - Note: `google-t5/t5-small` is a small non-instruction-tuned checkpoint and may produce imperfect or overly brief outputs without task-specific fine-tuning. An optional checkbox lets you explicitly compare `google/flan-t5-small` alongside it without silently replacing `t5-small`.
4. **Swap Tests:**
   - *Swap Test 1:* Gives BERT a sentence ending in `[MASK]` to show it only predicts one token slot rather than generating open-ended text.
   - *Swap Test 2:* Gives GPT-2 only the prefix before `[BLANK]` in a middle-blank sentence to show it ignores right-hand context and cannot perform true bidirectional infilling.

---

## Running Tests

```powershell
pytest -v
```

---

## Troubleshooting

- **Slow first run:** The initial run downloads model weights from Hugging Face Hub. Subsequent runs reuse the local disk cache.
- **MemoryError / system slowdown:** Keep `MAX_CACHED_MODELS=1` in `.env` and close memory-heavy apps before clicking **Run All Three Main Demos**.
- **SentencePiece / tokenizer error for T5:** Ensure `sentencepiece` and `protobuf` are installed (`pip install -r requirements.txt`).
- **Offline / network errors:** If weights are not yet cached locally, connect to the internet for the first download, or configure `HF_API_TOKEN` for API mode.
