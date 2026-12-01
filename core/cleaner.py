"""Post-processing cleaner and burstiness metrics calculator."""

from __future__ import annotations

import re
import statistics

# Common LLM preamble lines/prefixes to strip from generated prose
_META_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:sure|certainly|of course|absolutely|here(?:'s| is)(?: the| a)?)"
        r"[^:\n]{0,80}:\s*\n*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:rewritten|revised|humanized|updated|final|edited)\s+"
        r"(?:text|version|passage|draft|output)\s*:\s*\n*",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:output|response)\s*:\s*\n*", re.IGNORECASE),
)

# Common trailing LLM sign-offs to strip when they appear as a final line
_META_SUFFIX_PATTERN: re.Pattern[str] = re.compile(
    r"\n+(?:let me know if[^.\n]*\.?|hope this helps[!.]?|"
    r"i(?:'ve| have) rewritten[^.\n]*\.?|note:\s*[^\n]*)$",
    re.IGNORECASE,
)

# Robotic transition openers removed at paragraph starts and sentence boundaries
_ROBOTIC_OPENERS: tuple[str, ...] = (
    "furthermore",
    "moreover",
    "additionally",
    "consequently",
    "nevertheless",
    "nonetheless",
    "in conclusion",
    "in summary",
    "to summarize",
    "it is worth noting that",
    "it is important to note that",
    "needless to say",
    "notably",
    "importantly",
    "undoubtedly",
    "looking ahead",
)

_ROBOTIC_OPENER_RE: re.Pattern[str] = re.compile(
    r"(^|[.!?]\s+|\n\s*)(?:(?:"
    + "|".join(re.escape(op) for op in sorted(_ROBOTIC_OPENERS, key=len, reverse=True))
    + r")(?:\s*,\s*|\s+))",
    re.IGNORECASE,
)

# Abbreviations and decimals protected during sentence segmentation
_ABBREV_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:et al|e\.g|i\.e|Dr|Prof|Mr|Mrs|Ms|Fig|Eq|Vol|No|pp|vs|cf|U\.S|Ph\.D)\.",
    re.IGNORECASE,
)
_DECIMAL_PATTERN: re.Pattern[str] = re.compile(r"(\d)\.(\d)")
_WORD_PATTERN: re.Pattern[str] = re.compile(r"\b[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*\b")
_PAIRED_EM_DASH_RE: re.Pattern[str] = re.compile(r"\s*—\s*([^—\n]+?)\s*—\s*")


def _strip_meta_commentary(text: str) -> str:
    """Remove enclosing code fences and common LLM intro/outro chatter."""
    cleaned = text.strip()

    # Strip surrounding markdown fences if present
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()

    for _ in range(2):
        before = cleaned
        for pattern in _META_PREFIX_PATTERNS:
            cleaned = pattern.sub("", cleaned, count=1).lstrip()
        if cleaned == before:
            break

    cleaned = _META_SUFFIX_PATTERN.sub("", cleaned).strip()
    return cleaned


def _capitalize_after_removal(text: str, pos: int) -> str:
    """Capitalize the first alphabetic character starting at or after `pos`."""
    idx = pos
    while idx < len(text) and text[idx] in " \t\"'“‘(":
        idx += 1
    if idx < len(text) and text[idx].isalpha() and text[idx].islower():
        return text[:idx] + text[idx].upper() + text[idx + 1 :]
    return text


def _strip_robotic_openers(text: str) -> str:
    """Remove robotic transition openers and restore proper sentence capitalization."""
    result = text
    while True:
        match = _ROBOTIC_OPENER_RE.search(result)
        if not match:
            break
        boundary = match.group(1)
        start, end = match.span()
        # Preserve leading boundary (start of text, sentence end + space, or newline)
        result = result[:start] + boundary + result[end:]
        result = _capitalize_after_removal(result, start + len(boundary))
    return result


def _reduce_em_dashes(text: str) -> str:
    """Reduce excessive em-dashes while preserving natural punctuation."""
    # Convert ASCII double-hyphens used as em-dashes into standard em-dashes first
    normalized = re.sub(r"(?<=\S)\s*--\s*(?=\S)", " — ", text)
    if "—" not in normalized:
        return normalized

    words = _WORD_PATTERN.findall(normalized)
    # Allow at most 1 em-dash per ~250 words (0 if fewer than 2 em-dashes? No, up to 1 single
    # em-dash when the passage is long enough, and always break parenthetical pairs if dense).
    max_allowed = max(1, len(words) // 250)
    total_dashes = normalized.count("—")
    if total_dashes <= max_allowed:
        return normalized

    # First, convert parenthetical em-dash pairs ("A — B — C") into comma-delimited asides
    def _replace_pair(match: re.Match[str]) -> str:
        inner = match.group(1).strip().strip(",")
        return f", {inner}, "

    reduced = _PAIRED_EM_DASH_RE.sub(_replace_pair, normalized)

    # If remaining single em-dashes still exceed the budget, keep only the first `max_allowed`
    remaining = reduced.count("—")
    if remaining > max_allowed:
        kept = 0

        def _replace_excess_single(match: re.Match[str]) -> str:
            nonlocal kept
            kept += 1
            if kept <= max_allowed:
                return " — "
            return ", "

        reduced = re.sub(r"\s*—\s*", _replace_excess_single, reduced)

    # Clean up punctuation spacing artifacts introduced by replacements
    reduced = re.sub(r",\s*,+", ",", reduced)
    reduced = re.sub(r"\s+([,.;:!?])", r"\1", reduced)
    return reduced


def clean_text(text: str) -> str:
    """Clean LLM-generated prose by stripping chatter, robotic openers, and excess em-dashes."""
    if not text or not text.strip():
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _strip_meta_commentary(cleaned)
    cleaned = _strip_robotic_openers(cleaned)
    cleaned = _reduce_em_dashes(cleaned)

    # Normalize per-paragraph spacing while preserving paragraph breaks
    paragraphs = [
        re.sub(r"[ \t]+", " ", para).strip()
        for para in re.split(r"\n\s*\n", cleaned)
        if para.strip()
    ]
    return "\n\n".join(paragraphs)


def _split_sentences(text: str) -> list[str]:
    """Split prose into non-empty sentences while protecting abbreviations and decimals."""
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    protected = _DECIMAL_PATTERN.sub(r"\1<DOT>\2", protected)

    raw_sentences = re.split(r"[.!?]+(?:\s+|$)|\n+", protected)
    sentences: list[str] = []
    for raw in raw_sentences:
        restored = raw.replace("<DOT>", ".").strip()
        if restored and _WORD_PATTERN.search(restored):
            sentences.append(restored)
    return sentences


def compute_burstiness(text: str) -> dict[str, float | int]:
    """Compute sentence-length dispersion (burstiness) and structural counts for text."""
    if not text or not text.strip():
        return {
            "mean_sentence_len": 0.0,
            "std_dev_sentence_len": 0.0,
            "sentence_count": 0,
            "paragraph_count": 0,
            "word_count": 0,
        }

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    sentences = _split_sentences(normalized)
    sentence_lengths = [len(_WORD_PATTERN.findall(s)) for s in sentences]
    sentence_lengths = [length for length in sentence_lengths if length > 0]

    word_count = sum(sentence_lengths)
    sentence_count = len(sentence_lengths)
    paragraph_count = len(paragraphs)

    if sentence_count == 0:
        return {
            "mean_sentence_len": 0.0,
            "std_dev_sentence_len": 0.0,
            "sentence_count": 0,
            "paragraph_count": paragraph_count,
            "word_count": 0,
        }

    mean_len = statistics.fmean(sentence_lengths)
    std_dev = statistics.pstdev(sentence_lengths) if sentence_count > 1 else 0.0

    return {
        "mean_sentence_len": round(mean_len, 2),
        "std_dev_sentence_len": round(std_dev, 2),
        "sentence_count": sentence_count,
        "paragraph_count": paragraph_count,
        "word_count": word_count,
    }
