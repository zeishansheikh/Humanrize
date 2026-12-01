"""Surrogate AI detector ensemble (Desklib, RoBERTa, and optional Binoculars)."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from html import unescape
from typing import Any

import requests

from core import config
from core.cleaner import compute_burstiness

logger = logging.getLogger(__name__)

_AI_LABELS: frozenset[str] = frozenset(
    {"ai", "chatgpt", "generated", "machine", "fake", "bot", "llm", "label_1", "1"}
)
_HUMAN_LABELS: frozenset[str] = frozenset(
    {"human", "real", "organic", "natural", "label_0", "0"}
)
_LOCAL_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def _clean_for_local_detector(text: str) -> str:
    """Normalize markdown/whitespace artifacts (matches Fakespot RoBERTa preprocessing)."""
    cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`]*`", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[ \t\r\n]+", " ", unescape(cleaned))
    return cleaned.strip()


def _load_local_classifier(model_id: str) -> tuple[Any, Any, str]:
    """Lazily load and cache a local CPU detector model (`seq_cls` or `superannotate`)."""
    if model_id in _LOCAL_MODEL_CACHE:
        return _LOCAL_MODEL_CACHE[model_id]  # type: ignore[return-value]

    try:
        import json
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            RobertaConfig,
            RobertaModel,
        )
    except ImportError as exc:
        raise DetectorError(
            "Local fallback requires 'torch' and 'transformers' to be installed."
        ) from exc

    logger.info("Loading local CPU detector '%s' via transformers...", model_id)
    if model_id == "SuperAnnotate/ai-detector":
        cfg_path = hf_hub_download(model_id, "config.json")
        weights_path = hf_hub_download(model_id, "model.safetensors")
        with open(cfg_path, encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
        checkpoint = cfg_dict.get("pretrain_checkpoint", "FacebookAI/roberta-large")
        rob_cfg = RobertaConfig.from_pretrained(checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)

        class _SuperAnnotateRoBERTa(nn.Module):
            def __init__(self, roberta_cfg: RobertaConfig, num_labels: int = 1) -> None:
                super().__init__()
                self.roberta = RobertaModel(roberta_cfg, add_pooling_layer=False)
                self.dense = nn.Linear(roberta_cfg.hidden_size, num_labels)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                outputs = self.roberta(input_ids, attention_mask=attention_mask)
                cls_repr = outputs[0][:, 0, :]
                return self.dense(cls_repr)

        model = _SuperAnnotateRoBERTa(rob_cfg, num_labels=int(cfg_dict.get("num_labels", 1)))
        model.load_state_dict(load_file(weights_path), strict=False)
        model.to("cpu")
        model.eval()
        entry = (tokenizer, model, "superannotate")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        model.to("cpu")
        model.eval()
        entry = (tokenizer, model, "seq_cls")

    _LOCAL_MODEL_CACHE[model_id] = entry  # type: ignore[assignment]
    return entry


class DetectorError(Exception):
    """Raised when a remote or local AI detector fails to score text."""


@dataclass(frozen=True)
class TextChunk:
    """Sliding-window text chunk and its word count for weighted averaging."""

    text: str
    word_count: int


def chunk_text_sliding_window(
    text: str,
    window_words: int = 400,
    overlap_words: int = 50,
) -> list[TextChunk]:
    """Split text into overlapping word windows for long-document scoring."""
    words = text.split()
    if not words:
        return []
    if len(words) <= window_words:
        return [TextChunk(text=" ".join(words), word_count=len(words))]

    step = max(1, window_words - overlap_words)
    chunks: list[TextChunk] = []
    start = 0
    while start < len(words):
        window = words[start : start + window_words]
        chunks.append(TextChunk(text=" ".join(window), word_count=len(window)))
        if start + window_words >= len(words):
            break
        start += step
    return chunks


def _extract_ai_score_percent(payload: Any) -> float:
    """Parse Hugging Face text-classification JSON into an AI probability (0–100)."""
    candidates: list[dict[str, Any]] = []
    if isinstance(payload, list):
        if payload and isinstance(payload[0], list):
            candidates = [item for item in payload[0] if isinstance(item, dict)]
        else:
            candidates = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        if "error" in payload:
            raise DetectorError(f"Hugging Face API error: {payload['error']}")
        candidates = [payload]

    if not candidates:
        raise DetectorError(f"Unexpected Hugging Face response format: {payload!r}")

    ai_prob: float | None = None
    human_prob: float | None = None

    for item in candidates:
        label = str(item.get("label", "")).strip().lower()
        raw_score = item.get("score")
        if raw_score is None:
            continue
        prob = float(raw_score)
        if label in _AI_LABELS or any(tok in label for tok in ("ai", "chatgpt", "generated", "fake")):
            ai_prob = prob if ai_prob is None else max(ai_prob, prob)
        elif label in _HUMAN_LABELS or "human" in label or "real" in label:
            human_prob = prob if human_prob is None else max(human_prob, prob)

    if ai_prob is None and human_prob is not None:
        ai_prob = 1.0 - human_prob
    elif ai_prob is None and len(candidates) == 1 and "score" in candidates[0]:
        # Single-logit fallback when no recognizable label name is returned
        ai_prob = float(candidates[0]["score"])

    if ai_prob is None:
        raise DetectorError(f"Could not determine AI probability from labels: {candidates!r}")

    clamped = max(0.0, min(1.0, ai_prob))
    return round(clamped * 100.0, 2)


class BaseHFDetector:
    """Shared Hugging Face Inference API detector with sliding-window chunking and 503 retry."""

    def __init__(
        self,
        name: str,
        api_url: str,
        api_key: str | None = None,
        window_words: int = 400,
        overlap_words: int = 50,
        timeout: float = 30.0,
        loading_wait_seconds: float = 6.0,
        local_model_id: str | None = None,
        local_fallback: bool = False,
    ) -> None:
        self.name = name
        self.api_url = api_url
        self.api_key = (
            api_key
            if api_key is not None
            else (config.HF_API_KEY or os.getenv("HF_API_KEY", ""))
        ).strip()
        self.window_words = max(50, window_words)
        self.overlap_words = max(0, min(overlap_words, self.window_words - 1))
        self.timeout = timeout
        self.loading_wait_seconds = max(0.0, loading_wait_seconds)
        self.local_model_id = local_model_id
        self.local_fallback = local_fallback
        self._remote_blocked_reason: str | None = None

    def _score_chunk(self, chunk_text: str) -> float:
        """Send one chunk to Hugging Face Inference API, retrying once on 503 loading."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"inputs": chunk_text}

        for attempt in range(2):
            try:
                resp = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.Timeout as exc:
                raise DetectorError(f"{self.name} timed out after {self.timeout}s.") from exc
            except requests.RequestException as exc:
                raise DetectorError(f"{self.name} network error: {exc}") from exc

            if resp.status_code == 503:
                if attempt == 0:
                    logger.info(
                        "%s model is loading (503). Waiting %.1fs before retry...",
                        self.name,
                        self.loading_wait_seconds,
                    )
                    time.sleep(self.loading_wait_seconds)
                    continue
                raise DetectorError(f"{self.name} still loading (HTTP 503) after retry.")

            if resp.status_code == 429:
                raise DetectorError(f"{self.name} rate limited (HTTP 429).")

            if resp.status_code in {401, 402, 403}:
                reason = (
                    f"{self.name} HTTP {resp.status_code}: {resp.text[:200]}"
                    if resp.status_code == 402
                    else f"{self.name} authentication failed (HTTP {resp.status_code}). Check HF_API_KEY."
                )
                self._remote_blocked_reason = reason
                raise DetectorError(reason)

            if not resp.ok:
                raise DetectorError(
                    f"{self.name} failed with HTTP {resp.status_code}: {resp.text[:200]}"
                )

            try:
                data = resp.json()
            except ValueError as exc:
                raise DetectorError(f"{self.name} returned invalid JSON: {exc}") from exc

            return _extract_ai_score_percent(data)

        raise DetectorError(f"{self.name} failed unexpectedly.")

    def _score_local_cpu(self, chunks: list[TextChunk]) -> float:
        """Score text chunks locally on CPU using transformers."""
        if not self.local_model_id:
            raise DetectorError(f"{self.name} has no local model configured.")

        import torch

        tokenizer, model, arch_kind = _load_local_classifier(self.local_model_id)
        id2label = getattr(getattr(model, "config", None), "id2label", {}) or {}

        weighted_sum = 0.0
        total_weight = 0

        with torch.no_grad():
            for chunk in chunks:
                normalized_chunk = _clean_for_local_detector(chunk.text) or chunk.text
                encoded = tokenizer(
                    normalized_chunk,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                if arch_kind == "superannotate":
                    logit = model(encoded["input_ids"], encoded["attention_mask"]).squeeze()
                    chunk_score = round(float(torch.sigmoid(logit).item()) * 100.0, 2)
                else:
                    outputs = model(**encoded)
                    probs = torch.softmax(outputs.logits[0], dim=-1).tolist()
                    candidates = [
                        {"label": str(id2label.get(idx, f"LABEL_{idx}")), "score": float(prob)}
                        for idx, prob in enumerate(probs)
                    ]
                    chunk_score = _extract_ai_score_percent(candidates)
                weighted_sum += chunk_score * chunk.word_count
                total_weight += chunk.word_count

        return round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0

    def score(self, text: str) -> dict[str, Any]:
        """Score text across 400-word sliding windows, falling back to local CPU if enabled."""
        if not text or not text.strip():
            return {
                "detector": self.name,
                "score": None,
                "status": "empty_text",
                "message": "Input text is empty.",
                "chunks": 0,
            }

        chunks = chunk_text_sliding_window(
            text,
            window_words=self.window_words,
            overlap_words=self.overlap_words,
        )

        failure_reason: str | None = None
        failure_status = "error"

        if not self.api_key:
            failure_status = "missing_api_key"
            failure_reason = "HF_API_KEY is not configured."
        elif self._remote_blocked_reason is not None:
            failure_reason = self._remote_blocked_reason
        else:
            weighted_sum = 0.0
            total_weight = 0
            try:
                for chunk in chunks:
                    chunk_score = self._score_chunk(chunk.text)
                    weighted_sum += chunk_score * chunk.word_count
                    total_weight += chunk.word_count

                final_score = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0
                return {
                    "detector": self.name,
                    "score": final_score,
                    "status": "ok",
                    "source": "hf_api",
                    "message": f"Scored across {len(chunks)} chunk(s).",
                    "chunks": len(chunks),
                }
            except DetectorError as exc:
                failure_reason = str(exc)
                logger.warning("%s remote scoring failed: %s", self.name, failure_reason)

        if self.local_fallback and self.local_model_id:
            try:
                local_score = self._score_local_cpu(chunks)
                return {
                    "detector": self.name,
                    "score": local_score,
                    "status": "ok",
                    "source": "local_cpu",
                    "message": (
                        f"Scored locally on CPU ({self.local_model_id}) across {len(chunks)} chunk(s)."
                    ),
                    "chunks": len(chunks),
                }
            except Exception as exc:
                logger.warning("%s local CPU fallback failed: %s", self.name, exc)
                return {
                    "detector": self.name,
                    "score": None,
                    "status": failure_status,
                    "message": f"{failure_reason} | Local CPU fallback failed: {exc}",
                    "chunks": len(chunks),
                }

        return {
            "detector": self.name,
            "score": None,
            "status": failure_status,
            "message": failure_reason or f"{self.name} scoring failed.",
            "chunks": 0 if failure_status == "missing_api_key" else len(chunks),
        }


class DesklibDetector(BaseHFDetector):
    """Primary surrogate detector using `desklib/ai-text-detector-v1.01`."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str = config.DESKLIB_API_URL,
        window_words: int = 400,
        overlap_words: int = 50,
        timeout: float = 30.0,
        loading_wait_seconds: float = 6.0,
        local_fallback: bool = False,
    ) -> None:
        super().__init__(
            name="desklib",
            api_url=api_url,
            api_key=api_key,
            window_words=window_words,
            overlap_words=overlap_words,
            timeout=timeout,
            loading_wait_seconds=loading_wait_seconds,
            local_model_id=config.DESKLIB_MODEL_ID,
            local_fallback=local_fallback,
        )


class RobertaDetector(BaseHFDetector):
    """Secondary surrogate detector using RoBERTa (HF API + Fakespot local CPU fallback)."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str = config.ROBERTA_API_URL,
        window_words: int = 400,
        overlap_words: int = 50,
        timeout: float = 30.0,
        loading_wait_seconds: float = 6.0,
        local_fallback: bool = True,
        local_model_id: str = config.LOCAL_ROBERTA_FALLBACK_MODEL_ID,
    ) -> None:
        super().__init__(
            name="roberta",
            api_url=api_url,
            api_key=api_key,
            window_words=window_words,
            overlap_words=overlap_words,
            timeout=timeout,
            loading_wait_seconds=loading_wait_seconds,
            local_model_id=local_model_id,
            local_fallback=local_fallback,
        )


class BinocularsScorer:
    """Optional local Binoculars perplexity/cross-perplexity AI detector.

    Disabled by default (`ENABLE_LOCAL_BINOCULARS = False`) so CPU-only systems
    avoid loading multi-gigabyte observer/performer causal language models.
    """

    def __init__(self, enabled: bool | None = None) -> None:
        self.enabled = config.ENABLE_LOCAL_BINOCULARS if enabled is None else enabled
        self._bino: Any = None

    def _load_model(self) -> Any:
        if self._bino is not None:
            return self._bino
        try:
            from binoculars import Binoculars  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DetectorError(
                "Optional 'binoculars' package is not installed for local scoring."
            ) from exc

        self._bino = Binoculars()
        return self._bino

    def score(self, text: str) -> dict[str, Any]:
        """Return a 0–100 AI score when enabled and available, else a safe disabled/error status."""
        if not self.enabled:
            return {
                "detector": "binoculars",
                "score": None,
                "status": "disabled",
                "message": "Local Binoculars scorer is disabled (ENABLE_LOCAL_BINOCULARS=False).",
            }

        if not text or not text.strip():
            return {
                "detector": "binoculars",
                "score": None,
                "status": "empty_text",
                "message": "Input text is empty.",
            }

        try:
            bino = self._load_model()
            raw_bino_score = float(bino.compute_score(text))
            # Lower Binoculars score indicates AI-generated text (threshold ~0.9015)
            # Map smoothly into an approximate 0–100 AI likelihood percentage.
            ai_likelihood = max(0.0, min(100.0, (1.0 - min(max(raw_bino_score, 0.0), 1.5) / 1.5) * 100.0))
            return {
                "detector": "binoculars",
                "score": round(ai_likelihood, 2),
                "raw_score": round(raw_bino_score, 4),
                "status": "ok",
                "message": "Scored locally with Binoculars.",
            }
        except DetectorError as exc:
            return {
                "detector": "binoculars",
                "score": None,
                "status": "unavailable",
                "message": str(exc),
            }
        except Exception as exc:  # pragma: no cover - hardware/model dependent
            logger.warning("Binoculars scoring failed: %s", exc)
            return {
                "detector": "binoculars",
                "score": None,
                "status": "error",
                "message": f"Binoculars execution error: {exc}",
            }


class EnsembleDetector:
    """Combines Desklib, RoBERTa, and optional Binoculars into a resilient ensemble score."""

    def __init__(
        self,
        desklib: DesklibDetector | None = None,
        roberta: RobertaDetector | None = None,
        binoculars: BinocularsScorer | None = None,
        desklib_weight: float = config.DESKLIB_WEIGHT,
        roberta_weight: float = config.ROBERTA_WEIGHT,
        binoculars_weight: float = 0.20,
        hf_api_key: str | None = None,
    ) -> None:
        self.desklib = desklib or DesklibDetector(api_key=hf_api_key)
        self.roberta = roberta or RobertaDetector(api_key=hf_api_key)
        self.binoculars = binoculars or BinocularsScorer()
        self.desklib_weight = max(0.0, desklib_weight)
        self.roberta_weight = max(0.0, roberta_weight)
        self.binoculars_weight = max(0.0, binoculars_weight)

    def score(self, text: str) -> dict[str, Any]:
        """Score text across all active detectors, dynamically re-weighting on failures."""
        burstiness = compute_burstiness(text)
        desklib_res = self.desklib.score(text)
        roberta_res = self.roberta.score(text)

        weighted_candidates: list[tuple[float, float]] = []
        if desklib_res.get("score") is not None and self.desklib_weight > 0:
            weighted_candidates.append((float(desklib_res["score"]), self.desklib_weight))
        if roberta_res.get("score") is not None and self.roberta_weight > 0:
            weighted_candidates.append((float(roberta_res["score"]), self.roberta_weight))

        breakdown: dict[str, dict[str, Any]] = {
            "desklib": desklib_res,
            "roberta": roberta_res,
        }

        if self.binoculars.enabled:
            bino_res = self.binoculars.score(text)
            breakdown["binoculars"] = bino_res
            if bino_res.get("score") is not None and self.binoculars_weight > 0:
                weighted_candidates.append((float(bino_res["score"]), self.binoculars_weight))

        if weighted_candidates:
            total_weight = sum(weight for _, weight in weighted_candidates)
            ensemble_score = round(
                sum(score * weight for score, weight in weighted_candidates) / total_weight,
                2,
            )
            ensemble_score = max(0.0, min(100.0, ensemble_score))
            degraded = len(weighted_candidates) < (3 if self.binoculars.enabled else 2)
            available = True
        else:
            ensemble_score = 0.0
            degraded = True
            available = False

        return {
            "ensemble_score": ensemble_score,
            "available": available,
            "degraded": degraded,
            "breakdown": breakdown,
            "burstiness": burstiness,
        }
