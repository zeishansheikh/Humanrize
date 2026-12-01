"""Section-level deconstruct/restructure pipeline with adversarial detector loop."""

from __future__ import annotations

import re
from typing import Any, Callable

from core import config
from core.cleaner import clean_text, compute_burstiness
from core.detectors import EnsembleDetector
from core.llm_client import UnifiedLLMClient
from core.prompts import (
    build_adversarial_retry_prompt,
    build_deconstruct_prompt,
    build_restructure_prompt,
    normalize_tone,
)

ProgressCallback = Callable[[str], None]


def _split_oversized_paragraph(paragraph: str, max_words: int = 500) -> list[str]:
    """Split a single oversized paragraph along sentence boundaries to stay <= max_words."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if s.strip()]
    if len(sentences) <= 1:
        words = paragraph.split()
        return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current and current_words + sent_words > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def split_into_sections(
    text: str,
    min_words: int = 350,
    max_words: int = 500,
) -> list[str]:
    """Split input text into 350–500 word sections aligned to paragraph boundaries."""
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]

    paragraphs: list[str] = []
    for para in raw_paragraphs:
        if len(para.split()) > max_words:
            paragraphs.extend(_split_oversized_paragraph(para, max_words=max_words))
        else:
            paragraphs.append(para)

    sections: list[str] = []
    current_paras: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        if not current_paras:
            current_paras.append(para)
            current_words = para_words
        elif current_words + para_words <= max_words:
            current_paras.append(para)
            current_words += para_words
        else:
            sections.append("\n\n".join(current_paras))
            current_paras = [para]
            current_words = para_words

    if current_paras:
        # Merge a tiny trailing section back into the previous one if total stays <= max_words
        if sections and current_words < min_words // 2:
            combined_words = len(sections[-1].split()) + current_words
            if combined_words <= max_words:
                sections[-1] = f"{sections[-1]}\n\n" + "\n\n".join(current_paras)
            else:
                sections.append("\n\n".join(current_paras))
        else:
            sections.append("\n\n".join(current_paras))

    return sections


def _format_detector_breakdown(score_result: dict[str, Any]) -> str:
    """Format EnsembleDetector breakdown into a compact string for retry prompts."""
    breakdown = score_result.get("breakdown") or {}
    parts: list[str] = [f"Ensemble: {score_result.get('ensemble_score', 0.0):.1f}%"]
    for key in ("desklib", "roberta", "binoculars"):
        entry = breakdown.get(key)
        if isinstance(entry, dict) and entry.get("score") is not None:
            parts.append(f"{key.capitalize()}: {float(entry['score']):.1f}%")
    return ", ".join(parts)


class TurnitinHardenedPipeline:
    """Multi-paragraph deconstruct/restructure humanization pipeline with adversarial retries."""

    def __init__(
        self,
        llm_client: UnifiedLLMClient | None = None,
        detector: EnsembleDetector | None = None,
        min_section_words: int = 350,
        max_section_words: int = 500,
    ) -> None:
        self.llm = llm_client or UnifiedLLMClient()
        self.detector = detector or EnsembleDetector()
        self.min_section_words = min_section_words
        self.max_section_words = max_section_words

    @staticmethod
    def _emit_progress(progress_callback: ProgressCallback | None, message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    @staticmethod
    def _retry_temperature(retry_index: int, max_retries: int) -> float:
        """Interpolate adversarial retry temperature cleanly from 1.00 to 1.12."""
        if max_retries <= 1:
            return 1.02
        fraction = retry_index / (max_retries - 1)
        return round(1.0 + (1.12 - 1.0) * fraction, 3)

    def run(
        self,
        text: str,
        tone: str = "Academic",
        target_score: float = config.TARGET_AI_SCORE,
        max_retries: int = 4,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Run the full 4-step section pipeline and return humanized text plus metrics."""
        if not text or not text.strip():
            raise ValueError("Input text must be non-empty.")

        canonical_tone = normalize_tone(tone)
        max_retries = max(0, max_retries)
        burstiness_before = compute_burstiness(text)

        self._emit_progress(progress_callback, "Splitting document into 350–500 word sections...")
        sections = split_into_sections(
            text,
            min_words=self.min_section_words,
            max_words=self.max_section_words,
        )
        total_sections = len(sections)

        humanized_sections: list[str] = []
        attempts_per_section: list[int] = []
        section_baselines: list[dict[str, Any]] = []
        section_final_scores: list[dict[str, Any]] = []

        if total_sections > 1:
            self._emit_progress(progress_callback, "Scoring full-document baseline...")
            initial_scores = self.detector.score(text)
        else:
            initial_scores = None  # Reused from single-section baseline below

        for idx, section_text in enumerate(sections, start=1):
            prefix = f"[Section {idx}/{total_sections}]"

            # Baseline check for this section
            self._emit_progress(progress_callback, f"{prefix} Scoring baseline AI likelihood...")
            baseline_eval = self.detector.score(section_text)
            section_baselines.append(baseline_eval)
            if initial_scores is None:
                initial_scores = baseline_eval

            # Step 1: Deconstruct into unordered factual bullet notes
            self._emit_progress(progress_callback, f"{prefix} Step 1/4: Deconstructing into raw notes...")
            deconstruct_prompt = build_deconstruct_prompt(section_text)
            notes = self.llm.generate(deconstruct_prompt, temperature=0.2, max_tokens=650)

            # Step 2: Restructure into multi-paragraph target tone
            section_word_count = len(section_text.split())
            self._emit_progress(
                progress_callback,
                f"{prefix} Step 2/4: Restructuring prose ({canonical_tone})...",
            )
            restructure_prompt = build_restructure_prompt(
                notes=notes,
                tone=canonical_tone,
                target_words=section_word_count,
            )
            draft = self.llm.generate(
                restructure_prompt,
                temperature=1.0,
                max_tokens=900,
                top_p=0.95,
                frequency_penalty=0.6,
            )

            # Step 3: Clean LLM meta-chatter, robotic openers, and excess em-dashes
            self._emit_progress(progress_callback, f"{prefix} Step 3/4: Cleaning output...")
            candidate = clean_text(draft) or draft.strip()

            # Step 4: Adversarial Retry Loop
            self._emit_progress(
                progress_callback,
                f"{prefix} Step 4/4: Scoring initial rewrite with detector ensemble...",
            )
            best_eval = self.detector.score(candidate)
            best_text = candidate
            attempts = 1
            min_preserved_words = int(section_word_count * 0.58)

            detectors_available = best_eval.get("available", True)
            if detectors_available and best_eval["ensemble_score"] > target_score and max_retries > 0:
                for retry_idx in range(max_retries):
                    retry_temp = self._retry_temperature(retry_idx, max_retries)
                    self._emit_progress(
                        progress_callback,
                        f"{prefix} Adversarial retry {retry_idx + 1}/{max_retries} "
                        f"(current={best_eval['ensemble_score']:.1f}%, temp={retry_temp:.2f})...",
                    )
                    retry_prompt = build_adversarial_retry_prompt(
                        draft_text=best_text,
                        ai_score=best_eval["ensemble_score"],
                        tone=canonical_tone,
                        detector_breakdown=_format_detector_breakdown(best_eval),
                        target_words=section_word_count,
                    )
                    retry_raw = self.llm.generate(
                        retry_prompt,
                        temperature=retry_temp,
                        max_tokens=900,
                        top_p=0.95,
                        frequency_penalty=0.6,
                    )
                    retry_cleaned = clean_text(retry_raw) or retry_raw.strip()
                    retry_words = len(retry_cleaned.split())
                    if retry_words < min_preserved_words and len(best_text.split()) >= min_preserved_words:
                        self._emit_progress(
                            progress_callback,
                            f"{prefix} Retry candidate too short ({retry_words}w < {min_preserved_words}w); keeping fuller draft.",
                        )
                        attempts += 1
                        continue

                    retry_eval = self.detector.score(retry_cleaned)
                    attempts += 1

                    if retry_eval["ensemble_score"] < best_eval["ensemble_score"]:
                        best_text = retry_cleaned
                        best_eval = retry_eval

                    if best_eval["ensemble_score"] <= target_score:
                        self._emit_progress(
                            progress_callback,
                            f"{prefix} Target reached ({best_eval['ensemble_score']:.1f}% <= {target_score:.1f}%).",
                        )
                        break

            humanized_sections.append(best_text)
            attempts_per_section.append(attempts)
            section_final_scores.append(best_eval)

        self._emit_progress(progress_callback, "Reassembling sections and running final ensemble check...")
        final_text = "\n\n".join(humanized_sections)
        final_scores = self.detector.score(final_text)
        burstiness_after = compute_burstiness(final_text)

        self._emit_progress(progress_callback, "Pipeline complete.")
        return {
            "final_text": final_text,
            "initial_scores": initial_scores,
            "final_scores": final_scores,
            "attempts_per_section": attempts_per_section,
            "burstiness_before": burstiness_before,
            "burstiness_after": burstiness_after,
            "section_count": total_sections,
            "section_baselines": section_baselines,
            "section_final_scores": section_final_scores,
        }
