"""Build a resumable pre-2021 human academic SFT dataset (`AI -> Human`) via Groq."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import config
from core.cleaner import _strip_meta_commentary
from core.llm_client import LLMClientError, LLMRateLimitError, UnifiedLLMClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SFT_INSTRUCTION = (
    "Rewrite the following AI-generated academic passage into natural, bursty human "
    "scholarly prose while preserving all facts, metrics, citations, and domain terminology."
)

_REVERSE_AI_PROMPT = """Rewrite the human academic excerpt below into a polished, uniform, textbook-AI style passage of roughly the same length.

Requirements for the AI-style rewrite:
1. Keep every fact, number, citation, and technical finding intact.
2. Smooth out the rhythm so sentences have uniform medium-long length and predictable Subject-Verb openings.
3. Use formal transitions such as "Furthermore," "Moreover," "Additionally," or "In conclusion," where natural.
4. Output ONLY the rewritten passage with no preamble or commentary.

Human excerpt:
{human_text}"""


def _text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _clean_arxiv_chunk(text: str) -> str:
    """Normalize arXiv spacing/placeholder artifacts while keeping valid prose."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"@xmath\d+", "x", cleaned)
    cleaned = re.sub(r"@xcite", "[citation]", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_clean_academic_chunk(text: str, min_words: int, max_words: int) -> bool:
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    # Reject equation-heavy or symbol-corrupted chunks
    alpha_chars = sum(ch.isalpha() for ch in text)
    if len(text) == 0 or (alpha_chars / len(text)) < 0.65:
        return False
    if text.count("{") + text.count("}") > 6:
        return False
    return True


def _split_into_word_chunks(
    text: str,
    min_words: int = 150,
    max_words: int = 400,
) -> Iterator[str]:
    """Slice a document into clean 150–400 word prose chunks along sentence boundaries."""
    cleaned = _clean_arxiv_chunk(text)
    if not cleaned:
        return

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current and current_words + sent_words > max_words:
            candidate = " ".join(current)
            if _is_clean_academic_chunk(candidate, min_words, max_words):
                yield candidate
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        candidate = " ".join(current)
        if _is_clean_academic_chunk(candidate, min_words, max_words):
            yield candidate


def iter_local_human_chunks(
    raw_dir: Path,
    min_words: int,
    max_words: int,
) -> Iterator[str]:
    """Yield 150–400 word clean chunks from local `.txt` files in `data/raw_human/`."""
    txt_files = sorted(raw_dir.glob("*.txt"))
    for txt_path in txt_files:
        logger.info("Reading local human text file: %s", txt_path)
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
        yield from _split_into_word_chunks(content, min_words=min_words, max_words=max_words)


def iter_hf_arxiv_chunks(
    min_words: int,
    max_words: int,
    split: str = "train",
) -> Iterator[str]:
    """Stream pre-2021 academic prose from `ccdv/arxiv-summarization` on Hugging Face."""
    from datasets import load_dataset

    logger.info("Streaming 'ccdv/arxiv-summarization' (split=%s)...", split)
    dataset = load_dataset("ccdv/arxiv-summarization", split=split, streaming=True)
    try:
        for row in dataset:
            article = row.get("article") or ""
            if not article:
                continue
            # Take up to 2 chunks per paper to keep topical diversity high
            yielded = 0
            for chunk in _split_into_word_chunks(article, min_words=min_words, max_words=max_words):
                yield chunk
                yielded += 1
                if yielded >= 2:
                    break
    finally:
        del dataset


def load_processed_hashes(output_path: Path) -> set[str]:
    """Read existing JSONL output to resume cleanly without duplicating human chunks."""
    seen: set[str] = set()
    if not output_path.exists():
        return seen

    with output_path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line %d in %s.", line_num, output_path)
                continue
            human_out = record.get("output", "")
            if human_out:
                seen.add(_text_hash(human_out))
    return seen


def build_dataset(
    source: str = "auto",
    raw_dir: Path = PROJECT_ROOT / "data" / "raw_human",
    output_path: Path = PROJECT_ROOT / "data" / "sft_academic.jsonl",
    max_samples: int = 500,
    sleep_seconds: float = 5.0,
    min_words: int = 150,
    max_words: int = 400,
) -> int:
    """Generate `(instruction, input [AI], output [Human])` JSONL pairs resumably."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes = load_processed_hashes(output_path)
    existing_count = len(seen_hashes)
    logger.info("Resuming with %d existing sample(s) in %s.", existing_count, output_path)
    if existing_count >= max_samples:
        logger.info("Target of %d samples already reached.", max_samples)
        return existing_count

    use_local = source == "local" or (source == "auto" and any(raw_dir.glob("*.txt")))
    if use_local:
        chunk_iter = iter_local_human_chunks(raw_dir, min_words=min_words, max_words=max_words)
    else:
        chunk_iter = iter_hf_arxiv_chunks(min_words=min_words, max_words=max_words)

    client = UnifiedLLMClient(
        backend="groq",
        groq_model=config.DEFAULT_GROQ_MODEL,
        fallback_groq_model=config.FALLBACK_GROQ_MODEL,
    )

    total_count = existing_count
    try:
        with output_path.open("a", encoding="utf-8") as out_fh:
            for human_chunk in chunk_iter:
                if total_count >= max_samples:
                    break

                chunk_hash = _text_hash(human_chunk)
                if chunk_hash in seen_hashes:
                    continue

                prompt = _REVERSE_AI_PROMPT.format(human_text=human_chunk)
                try:
                    ai_raw = client.generate(prompt, temperature=0.45, max_tokens=550)
                except LLMRateLimitError as exc:
                    logger.warning("Rate limit persisted (%s). Sleeping 15s and skipping chunk.", exc)
                    time.sleep(15.0)
                    continue
                except LLMClientError as exc:
                    logger.warning("Groq generation failed (%s). Skipping chunk.", exc)
                    continue

                ai_input = _strip_meta_commentary(ai_raw)
                if not ai_input or len(ai_input.split()) < min_words // 2:
                    continue

                record = {
                    "instruction": DEFAULT_SFT_INSTRUCTION,
                    "input": ai_input,
                    "output": human_chunk,
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()

                seen_hashes.add(chunk_hash)
                total_count += 1
                logger.info("Saved SFT pair %d/%d.", total_count, max_samples)

                if total_count < max_samples and sleep_seconds > 0:
                    time.sleep(sleep_seconds)
    finally:
        close_fn = getattr(chunk_iter, "close", None)
        if callable(close_fn):
            close_fn()
        del chunk_iter
        gc.collect()

    logger.info("Finished dataset build. Total pairs in %s: %d", output_path, total_count)
    return total_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build pre-2021 academic AI->Human SFT dataset via Groq."
    )
    parser.add_argument(
        "--source",
        choices=("auto", "hf", "local"),
        default="auto",
        help="Input source: 'local' (data/raw_human/*.txt), 'hf' (ccdv/arxiv-summarization), or 'auto'.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_human",
        help="Directory containing local .txt files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "sft_academic.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--sleep", type=float, default=5.0)
    parser.add_argument("--min-words", type=int, default=150)
    parser.add_argument("--max-words", type=int, default=400)
    args = parser.parse_args()

    build_dataset(
        source=args.source,
        raw_dir=args.raw_dir,
        output_path=args.output,
        max_samples=args.max_samples,
        sleep_seconds=args.sleep,
        min_words=args.min_words,
        max_words=args.max_words,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    logging.shutdown()
    # PyArrow/Xet background C++ threads in `datasets` streaming can trigger PyGILState_Release on exit
    if args.source in ("auto", "hf"):
        os._exit(0)


if __name__ == "__main__":
    main()
