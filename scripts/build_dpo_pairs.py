"""Generate DPO preference pairs (`prompt`, `chosen`, `rejected`) scored locally on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import config
from core.cleaner import clean_text
from core.detectors import RobertaDetector
from core.llm_client import LLMClientError, LLMRateLimitError, UnifiedLLMClient
from core.prompts import build_deconstruct_prompt, build_restructure_prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_TEMPERATURES: tuple[float, ...] = (0.35, 0.90, 1.08)


def _prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(" ".join(prompt_text.split()).encode("utf-8")).hexdigest()


def _load_checkpoint(checkpoint_path: Path, output_path: Path) -> set[str]:
    """Load processed prompt hashes from checkpoint file and existing DPO JSONL."""
    seen: set[str] = set()
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            h = line.strip()
            if h:
                seen.add(h)
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if rec.get("prompt"):
                    seen.add(_prompt_hash(rec["prompt"]))
    return seen


def _record_checkpoint(checkpoint_path: Path, prompt_hash: str) -> None:
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(prompt_hash + "\n")


def _load_ai_records(input_path: Path) -> list[dict[str, str]]:
    """Read `(instruction, input)` records from `sft_academic.jsonl`."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found at {input_path}. Run scripts/build_academic_dataset.py first."
        )

    records: list[dict[str, str]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Skipping invalid JSON on line %d in %s.", line_num, input_path)
                continue
            ai_text = str(item.get("input", "")).strip()
            instruction = str(
                item.get(
                    "instruction",
                    "Rewrite the following AI-generated academic passage into natural, bursty human "
                    "scholarly prose while preserving all facts, metrics, citations, and domain terminology.",
                )
            ).strip()
            if ai_text:
                records.append({"instruction": instruction, "input": ai_text})
    return records


def build_dpo_pairs(
    input_path: Path = PROJECT_ROOT / "data" / "sft_academic.jsonl",
    output_path: Path = PROJECT_ROOT / "data" / "dpo_pairs.jsonl",
    max_pairs: int = 300,
    min_score_margin: float = 35.0,
    temperatures: tuple[float, ...] = DEFAULT_TEMPERATURES,
    backend: str = "groq",
    sleep_seconds: float = 4.5,
) -> int:
    """Create DPO pairs where `score(rejected) - score(chosen) >= min_score_margin`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".checkpoint")

    records = _load_ai_records(input_path)
    seen_hashes = _load_checkpoint(checkpoint_path, output_path)

    existing_pairs = 0
    if output_path.exists():
        existing_pairs = sum(
            1 for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    logger.info("Resuming DPO builder with %d existing pair(s).", existing_pairs)
    if existing_pairs >= max_pairs:
        return existing_pairs

    llm = UnifiedLLMClient(backend=backend)
    detector = RobertaDetector(
        api_key="",  # Force local CPU scoring with zero remote HF API calls
        local_fallback=True,
        local_model_id=config.LOCAL_ROBERTA_FALLBACK_MODEL_ID,
    )
    logger.info("Using local CPU detector: %s", config.LOCAL_ROBERTA_FALLBACK_MODEL_ID)

    saved_pairs = existing_pairs
    with output_path.open("a", encoding="utf-8") as out_fh:
        for idx, rec in enumerate(records, start=1):
            if saved_pairs >= max_pairs:
                break

            dpo_prompt = f"{rec['instruction']}\n\n{rec['input']}"
            p_hash = _prompt_hash(dpo_prompt)
            if p_hash in seen_hashes:
                continue

            try:
                notes = llm.generate(
                    build_deconstruct_prompt(rec["input"]),
                    temperature=0.2,
                    max_tokens=650,
                )
            except LLMRateLimitError:
                logger.warning("Groq rate limit during deconstruct. Sleeping 15s...")
                time.sleep(15.0)
                continue
            except LLMClientError as exc:
                logger.warning("Deconstruct failed on item %d: %s", idx, exc)
                continue

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            target_words = len(rec["input"].split())
            scored_candidates: list[tuple[float, str]] = []
            for temp in temperatures:
                try:
                    raw_rewrite = llm.generate(
                        build_restructure_prompt(
                            notes=notes,
                            tone="Academic",
                            target_words=target_words,
                        ),
                        temperature=temp,
                        max_tokens=900,
                        top_p=0.95,
                        frequency_penalty=0.6,
                    )
                    cleaned = clean_text(raw_rewrite) or raw_rewrite.strip()
                except LLMRateLimitError:
                    logger.warning("Groq rate limit during restructure. Sleeping 15s...")
                    time.sleep(15.0)
                    continue
                except LLMClientError as exc:
                    logger.warning("Candidate generation failed (temp=%.2f): %s", temp, exc)
                    continue

                score_res = detector.score(cleaned)
                if score_res.get("score") is not None:
                    scored_candidates.append((float(score_res["score"]), cleaned))
                else:
                    logger.warning("Local detector failed to score candidate: %s", score_res.get("message"))

                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            seen_hashes.add(p_hash)
            _record_checkpoint(checkpoint_path, p_hash)

            if len(scored_candidates) < 2:
                continue

            scored_candidates.sort(key=lambda item: item[0])
            chosen_score, chosen_text = scored_candidates[0]
            rejected_score, rejected_text = scored_candidates[-1]
            margin = rejected_score - chosen_score

            if margin >= min_score_margin and chosen_text != rejected_text:
                pair = {
                    "prompt": dpo_prompt,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                }
                out_fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
                out_fh.flush()
                saved_pairs += 1
                logger.info(
                    "Saved DPO pair %d/%d (chosen=%.1f%%, rejected=%.1f%%, margin=%.1f).",
                    saved_pairs,
                    max_pairs,
                    chosen_score,
                    rejected_score,
                    margin,
                )
            else:
                logger.info(
                    "Skipped item %d (margin=%.1f < %.1f).",
                    idx,
                    margin,
                    min_score_margin,
                )

    logger.info("Finished DPO pair generation. Total pairs: %d", saved_pairs)
    return saved_pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build DPO preference pairs scored locally via SuperAnnotate/ai-detector."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "sft_academic.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "dpo_pairs.jsonl",
    )
    parser.add_argument("--max-pairs", type=int, default=300)
    parser.add_argument("--min-margin", type=float, default=35.0)
    parser.add_argument(
        "--num-candidates",
        type=int,
        choices=(2, 3),
        default=3,
    )
    parser.add_argument("--backend", choices=("groq", "auto"), default="groq")
    parser.add_argument("--sleep", type=float, default=4.5)
    args = parser.parse_args()

    temps = DEFAULT_TEMPERATURES[: args.num_candidates]
    build_dpo_pairs(
        input_path=args.input,
        output_path=args.output,
        max_pairs=args.max_pairs,
        min_score_margin=args.min_margin,
        temperatures=temps,
        backend=args.backend,
        sleep_seconds=args.sleep,
    )


if __name__ == "__main__":
    main()
