"""CLI end-to-end verification script for TurnitinHardenedPipeline."""

from __future__ import annotations

import argparse
import sys

from core import config
from core.cleaner import compute_burstiness
from core.llm_client import LLMClientError, LLMUnavailableError, UnifiedLLMClient
from core.pipeline import TurnitinHardenedPipeline

SAMPLE_ACADEMIC_AI_TEXT = """Artificial intelligence has become an indispensable component of modern educational technology, fundamentally transforming how institutions deliver personalized instruction and evaluate student performance across diverse academic disciplines. Furthermore, adaptive learning platforms utilize machine learning algorithms to analyze individual comprehension patterns and dynamically adjust curriculum difficulty in real time. These systems leverage vast quantities of behavioral telemetry to identify conceptual knowledge gaps before students fall behind in foundational coursework. By continuously modeling learner trajectories, instructional software aims to deliver scalable academic support that previously required intensive one-on-one tutoring.

Moreover, automated feedback mechanisms play a crucial role in scaling high-quality formative assessment across large university lecture courses and online degree programs. Traditional grading workflows often struggle to provide timely, individualized commentary when enrollment exceeds several hundred participants per semester. Consequently, natural language processing models have been deployed to evaluate open-ended written responses, summarize recurring conceptual misunderstandings, and generate targeted remediation exercises tailored to specific cohorts. Empirical evaluations indicate that rapid feedback cycles foster stronger metacognitive reflection and sustained academic engagement among undergraduate learners. In addition, faculty members report that automated triage of routine assignments frees valuable instructional hours for deeper seminar discussion and laboratory mentorship.

Nevertheless, the widespread integration of algorithmic tools into higher education raises paramount ethical and pedagogical considerations that warrant careful institutional scrutiny. In particular, scholars underscore the persistent risk of algorithmic bias when predictive models are trained on historically skewed demographic and assessment records. Additionally, over-reliance on automated writing assistants may inadvertently diminish students' capacity for independent critical synthesis, rigorous citation habits, and original argumentation. Beyond technical accuracy, privacy advocates highlight concerns regarding continuous student surveillance and long-term retention of sensitive learning analytics. Therefore, educational policymakers must establish transparent governance frameworks that balance technological efficiency with rigorous academic integrity and equitable student protections. In conclusion, thoughtful human oversight remains essential to ensure that artificial intelligence augments rather than replaces meaningful intellectual mentorship in contemporary universities, preserving scholarly rigor while expanding access to personalized educational resources."""


def _print_score_block(title: str, score_data: dict) -> None:
    print(f"\n--- {title} ---")
    if not score_data.get("available", True):
        print("Ensemble Score : Unavailable (check HF_API_KEY or Hugging Face API connectivity)")
    else:
        print(f"Ensemble Score : {score_data['ensemble_score']:.2f}%")
    breakdown = score_data.get("breakdown") or {}
    for name in ("desklib", "roberta", "binoculars"):
        entry = breakdown.get(name)
        if isinstance(entry, dict):
            score_val = f"{entry['score']:.2f}%" if entry.get("score") is not None else "N/A"
            print(f"  {name.capitalize():<10}: {score_val} ({entry.get('status')}: {entry.get('message')})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end CLI verification for TurnitinHardenedPipeline."
    )
    parser.add_argument("--backend", choices=("auto", "groq", "ollama"), default="auto")
    parser.add_argument("--tone", default="Academic")
    parser.add_argument("--target-score", type=float, default=config.TARGET_AI_SCORE)
    parser.add_argument("--max-retries", type=int, default=4)
    args = parser.parse_args()

    input_stats = compute_burstiness(SAMPLE_ACADEMIC_AI_TEXT)
    print(
        f"Sample input: {input_stats['word_count']} words, "
        f"{input_stats['paragraph_count']} paragraphs, "
        f"{input_stats['sentence_count']} sentences."
    )

    llm_client = UnifiedLLMClient(backend=args.backend)
    pipeline = TurnitinHardenedPipeline(llm_client=llm_client)

    try:
        result = pipeline.run(
            text=SAMPLE_ACADEMIC_AI_TEXT,
            tone=args.tone,
            target_score=args.target_score,
            max_retries=args.max_retries,
            progress_callback=lambda msg: print(f"[progress] {msg}"),
        )
    except LLMUnavailableError as exc:
        print(f"\n[ERROR] LLM backend unavailable: {exc}", file=sys.stderr)
        print("Ensure GROQ_API_KEY is set in .env or local Ollama is running.", file=sys.stderr)
        return 1
    except LLMClientError as exc:
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1

    _print_score_block("Initial Scores", result["initial_scores"])
    _print_score_block("Final Scores", result["final_scores"])

    print("\n--- Burstiness ---")
    print(f"Before : {result['burstiness_before']}")
    print(f"After  : {result['burstiness_after']}")
    print(f"Attempts per section: {result['attempts_per_section']}")
    print(f"Served by: {llm_client.last_backend_used} ({llm_client.last_model_used})")

    print("\n--- Final Humanized Text ---")
    print(result["final_text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
