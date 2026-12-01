"""Core configuration constants and environment settings for AI Humanizer."""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

# Environment credentials and local server configuration
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
HF_API_KEY: str = os.getenv("HF_API_KEY", "").strip()
OLLAMA_HOST: str = (os.getenv("OLLAMA_HOST", "http://localhost:11434").strip() or "http://localhost:11434").rstrip("/")

# LLM model identifiers
DEFAULT_GROQ_MODEL: str = "qwen/qwen3.8-27b"
FALLBACK_GROQ_MODEL: str = "openai/gpt-oss-20b"
GROQ_MODEL: str = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
GROQ_FALLBACK_CANDIDATES: tuple[str, ...] = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)
DEFAULT_OLLAMA_MODEL: str = "academic-humanizer"
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL

# Hugging Face Inference API endpoints for surrogate AI detectors
DESKLIB_MODEL_ID: str = "desklib/ai-text-detector-v1.01"
ROBERTA_MODEL_ID: str = "Hello-SimpleAI/chatgpt-detector-roberta"
LOCAL_ROBERTA_FALLBACK_MODEL_ID: str = "SuperAnnotate/ai-detector"

DESKLIB_API_URL: str = f"https://router.huggingface.co/hf-inference/models/{DESKLIB_MODEL_ID}"
ROBERTA_API_URL: str = f"https://router.huggingface.co/hf-inference/models/{ROBERTA_MODEL_ID}"

# Ensemble scoring weights and thresholds
DESKLIB_WEIGHT: float = 0.65
ROBERTA_WEIGHT: float = 0.35
TARGET_AI_SCORE: float = 15.0
ENABLE_LOCAL_BINOCULARS: bool = False

# Overused AI clichés and high-perplexity-drop phrases to avoid or scrub
BANNED_AI_PHRASES: list[str] = [
    "delve",
    "delve into",
    "delving into",
    "tapestry",
    "rich tapestry",
    "paramount",
    "indispensable",
    "underscore",
    "underscores",
    "pivotal",
    "realm",
    "landscape",
    "evolving landscape",
    "furthermore",
    "moreover",
    "testament",
    "a testament to",
    "foster",
    "fostering",
    "intricate",
    "multifaceted",
    "leverage",
    "utilize",
    "notably",
    "importantly",
    "consequently",
    "additionally",
    "nevertheless",
    "nonetheless",
    "in conclusion",
    "in summary",
    "to summarize",
    "it is worth noting",
    "it is important to note",
    "needless to say",
    "plays a crucial role",
    "crucial",
    "vital",
    "cornerstone",
    "linchpin",
    "beacon",
    "paradigm",
    "paradigm shift",
    "synergy",
    "holistic",
    "robust",
    "seamless",
    "seamlessly",
    "streamline",
    "bolster",
    "augment",
    "catalyze",
    "illuminate",
    "elucidate",
    "nuanced",
    "plethora",
    "myriad",
    "ubiquitous",
    "ever-evolving",
    "rapidly evolving",
    "groundbreaking",
    "cutting-edge",
    "game-changer",
    "double-edged sword",
    "shed light on",
    "pave the way",
    "bridge the gap",
    "embark on",
    "spearhead",
    "harness",
    "unleash",
    "unlock",
    "looking ahead",
    "twin pillars",
    "permeates",
    "broad spectrum",
    "a broad spectrum",
    "possesses considerable capacity",
    "considerable capacity",
]
