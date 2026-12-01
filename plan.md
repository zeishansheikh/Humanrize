# Technical Implementation Plan

## 1. Tech Stack
- **Language:** Python 3.10+
- **Local UI & Server:** Streamlit (`localhost:8501`)
- **Primary Local Runtime:** Ollama (`http://localhost:11434/api/chat`)
- **Fallback & Dataset LLM:** Groq Python SDK (`llama-3.3-70b-versatile`)
- **Detector APIs:** Hugging Face Inference API (`desklib/ai-text-detector-v1.01`, `Hello-SimpleAI/chatgpt-detector-roberta`) + optional local Binoculars scorer
- **Fine-Tuning (Kaggle GPU):** `unsloth`, `trl` (`SFTTrainer`, `DPOTrainer`), `datasets`, `transformers`
- **Config:** `python-dotenv`

## 2. Project Directory Structure
```text
ai-humanizer/
├── .env                          # GROQ_API_KEY, HF_API_KEY, OLLAMA_HOST, OLLAMA_MODEL
├── .env.example                  # Template for environment variables
├── requirements.txt              # Local app dependencies
├── goal.md                       # Project goal
├── plan.md                       # Architecture & build plan
├── app.py                        # Streamlit localhost UI
├── test_pipeline.py              # CLI end-to-end verification script
├── data/                         # Auto-created folder for JSONL datasets
├── scripts/
│   ├── build_academic_dataset.py # Fetches pre-2021 human text & reverse-generates AI text via Groq
│   └── build_dpo_pairs.py        # Scores candidate rewrites via Desklib to build (chosen, rejected) pairs
├── training/
│   ├── train_sft_dpo.py          # Kaggle T4x2 Unsloth SFT -> DPO -> Q4_K_M GGUF export script
│   └── Modelfile                 # Ollama Modelfile for loading the exported GGUF
└── core/
    ├── __init__.py
    ├── config.py                 # Models, detector URLs, ensemble weights, banned AI clichés
    ├── llm_client.py             # Unified client for Local Ollama + Groq API fallback
    ├── prompts.py                # Section deconstruct, multi-paragraph restructure, adversarial retry prompts
    ├── cleaner.py                # Post-processor + burstiness metrics calculator
    ├── detectors.py              # Desklib + RoBERTa + optional Binoculars ensemble scorer
    └── pipeline.py               # Section chunking, 3-step rewrite, and adversarial retry loop