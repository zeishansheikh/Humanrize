# Project Goal: Turnitin-Hardened Localhost AI Humanizer (Hybrid Fine-Tuned + Adversarial Pipeline)

## Objective
Build a 100% free, localhost-only AI Text Humanizer web application combining:
1. A **multi-paragraph restructuring pipeline** (to defeat AI paraphrasing detectors).
2. A **multi-detector adversarial retry loop** (Desklib + RoBERTa ensemble, with optional Binoculars).
3. A **custom fine-tuned local LLM** (Llama-3.2-3B trained via SFT + DPO on pre-2021 academic human text) served locally through Ollama, with Groq API as an immediate out-of-the-box fallback.

## Target Outcome
- Works immediately on localhost (`streamlit run app.py`) using the free Groq API + Desklib/RoBERTa adversarial loop.
- Includes complete, resumable scripts to generate a pre-2021 academic reverse dataset (`AI -> Human`) and DPO preference pairs, plus a Kaggle T4x2 Unsloth training script to export a 4-bit GGUF model for local Ollama inference.
- Targets 90%+ bypass rates across ZeroGPT, QuillBot, GPTZero, and strong resilience against academic sliding-window detectors like Turnitin while preserving factual accuracy and natural academic prose.

## Core Technical Principles
1. **Section-Level Restructuring (Anti-Paraphrase):** Process 300–500 word sections instead of single sentences. Reorder non-dependent arguments and merge/split paragraphs so there is no 1-to-1 sentence alignment with the original AI text.
2. **Syntax Variation > Synonym Swapping:** Keep accurate domain/academic terminology. Avoid thesaurus-style weird synonyms (which trigger paraphrase detectors). Achieve high burstiness by varying clause placement and mixing short (5–9 words) and complex (20–30 words) sentences.
3. **Strong Surrogate Ensemble:** Score candidates with `desklib/ai-text-detector-v1.01` (primary) and `Hello-SimpleAI/chatgpt-detector-roberta` (secondary) via Hugging Face Inference API, retrying automatically until the ensemble AI score drops to `<= 15%`.
4. **100% Free Stack:** Groq Free Tier, Hugging Face Inference API Free Tier, Kaggle Free GPU (30 hrs/week), and Local Ollama + Streamlit.

## Definition of Done
- Localhost Streamlit app runs cleanly with both `Groq API` and `Local Ollama (Fine-Tuned)` backends.
- Live progress tracker displays each pipeline stage and adversarial retry attempt.
- UI displays Original vs. Humanized text side-by-side, per-detector AI scores, ensemble score delta, burstiness (sentence-length std dev) before/after, and one-click copy.
- Dataset generation scripts (`scripts/`) and Kaggle Unsloth SFT+DPO script (`training/`) are complete and ready to execute.