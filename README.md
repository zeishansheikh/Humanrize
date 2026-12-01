# Humanrize — Turnitin-Hardened Localhost AI Text Humanizer

A free, localhost-first AI Text Humanizer combining multi-paragraph structural rewriting, an ensemble AI-detector adversarial retry loop, and optional custom fine-tuning (SFT + DPO on `Llama-3.2-3B-Instruct` via Unsloth & Ollama).

## Key Features

- **Multi-Paragraph Structural Pipeline (`core/pipeline.py`, `core/prompts.py`)**: Processes 300–500 word sections through deconstruction into factual notes, multi-paragraph restructuring, and post-processing cleanup rather than word-by-word synonym swapping.
- **Adversarial Detector Loop (`core/detectors.py`)**: Scores candidates using an ensemble of `desklib/ai-text-detector-v1.01` and `Hello-SimpleAI/chatgpt-detector-roberta` (via Hugging Face Inference API, with local CPU RoBERTa fallback) and iteratively refines flagged sections until the target ensemble AI score is met.
- **Dual LLM Backend (`core/llm_client.py`)**: Supports local Ollama inference (`academic-humanizer` or any configured model) with automatic fallback to Groq API.
- **Post-Processing & Burstiness Metrics (`core/cleaner.py`)**: Scrubs common AI cliché phrases and computes sentence-length standard deviation (burstiness) before and after rewriting.
- **Streamlit Web UI & CLI Verification (`app.py`, `test_pipeline.py`)**: Interactive localhost UI with side-by-side comparison, per-detector scores, and retry tracking, plus a CLI test script.
- **Dataset & Fine-Tuning Pipeline (`scripts/`, `training/`)**: Resumable scripts to build pre-2021 academic SFT (`AI -> Human`) and DPO preference datasets, plus a Kaggle T4x2 Unsloth script (`training/train_sft_dpo.py`) to export a `Q4_K_M` GGUF model for Ollama (`training/Modelfile`).

## Project Structure

```text
├── app.py                          # Streamlit localhost UI
├── test_pipeline.py                # CLI end-to-end verification script
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── goal.md                         # Project goals and design principles
├── plan.md                         # Architecture and implementation plan
├── core/
│   ├── config.py                   # Models, detector URLs, weights, banned phrases
│   ├── llm_client.py               # Unified Ollama + Groq LLM client
│   ├── prompts.py                  # Deconstruct, restructure, and retry prompts
│   ├── cleaner.py                  # Post-processor and burstiness calculator
│   ├── detectors.py                # Desklib + RoBERTa (+ optional Binoculars) scorer
│   └── pipeline.py                 # Section chunking and adversarial retry loop
├── scripts/
│   ├── build_academic_dataset.py   # Pre-2021 human academic SFT dataset builder
│   └── build_dpo_pairs.py          # DPO preference pair generator
├── training/
│   ├── train_sft_dpo.py            # Unsloth SFT -> DPO -> Q4_K_M GGUF training script
│   └── Modelfile                   # Ollama Modelfile for the fine-tuned GGUF model
└── data/                           # SFT and DPO JSONL datasets
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Fill in `GROQ_API_KEY`, `HF_API_KEY`, and optionally `OLLAMA_HOST` / `OLLAMA_MODEL` in `.env`.

3. **Run the Streamlit UI**:
   ```bash
   streamlit run app.py
   ```

4. **Run the CLI verification script**:
   ```bash
   python test_pipeline.py --backend auto --tone Academic
   ```
