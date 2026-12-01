"""Prompt templates and builders for multi-paragraph academic humanization."""

from __future__ import annotations

from typing import Iterable

from core import config

VALID_TONES: tuple[str, ...] = ("Academic", "Casual", "Professional", "Blog")

TONE_GUIDANCE: dict[str, str] = {
    "Academic": (
        "Write in a rigorous, natural scholarly register suitable for peer-reviewed humanities or "
        "scientific prose. Do NOT use casual contractions (never write don't, it's, can't, won't, "
        "they're, or we're). Preserve exact domain terminology, methodologies, and citations."
    ),
    "Casual": (
        "Write in a relaxed, natural, everyday voice as if explaining the ideas clearly to a smart "
        "colleague. Natural contractions are encouraged where they sound organic, while keeping all "
        "factual details accurate."
    ),
    "Professional": (
        "Write in crisp, authoritative workplace prose suitable for an executive brief or industry "
        "report. Favor direct active constructions, concise clarity, and measured analytical tone."
    ),
    "Blog": (
        "Write in an engaging, accessible editorial style with clear narrative momentum. Keep "
        "technical facts accurate while making transitions feel conversational and reader-focused."
    ),
}

SECTION_DECONSTRUCT_PROMPT: str = """Rewrite the passage below into simple, blunt factual bullet points for a colleague.

Strict rules:
1. Translate ALL abstract academic/AI jargon into plain everyday words (for example: use "click logs" instead of "behavioral telemetry", "think about how they learn" instead of "metacognitive reflection", "extra practice" instead of "remediation exercises", "clear privacy rules" instead of "transparent governance frameworks", "faculty mentoring" instead of "intellectual mentorship").
2. Keep every single concrete fact, percentage, metric, citation, and causal link accurate without adding new claims.
3. Destroy the original sentence structure and shuffle independent points so the bullet order does NOT mirror the original paragraphs.
4. Output ONLY the raw bullet list with no heading or commentary.

Section to deconstruct:
{section_text}"""

RESTRUCTURE_PROMPT: str = """Rewrite these bullet notes into 2–3 plain, descriptive paragraphs (~{word_budget_hint}, roughly 10–14 sentences total) in {tone} style ({tone_rules}).

Rules:
1. Plain descriptive reporting: Write like a colleague summarizing facts directly. Never open with sweeping theme claims ("AI is now a core part...", "Educational technology leverages...") and never add a concluding moral ("This supervision ensures...", "This approach aims to keep high standards."). Stop cleanly after the last concrete fact.
2. Clean sentence endings: NEVER attach trailing ", -ing" or ", which" summary tails (", adjusting...", ", allowing...", ", giving...", ", which allows..."). End sentences directly on their main clause.
3. Natural burstiness & zero triplets: Mix two brief 5–8 word sentences with longer 20–32 word flowing sentences joined by "because", "so", "when", "yet", or "though". Never use 3-item "A, B, and C" parallel lists.
4. Strictly avoid all banned AI clichés: {banned_phrases}
5. Output ONLY the rewritten prose with no preamble or commentary.

Notes:
{notes}"""

ADVERSARIAL_RETRY_PROMPT: str = """An AI detector flagged this draft ({ai_score_summary}). Rewrite it so it reads like candid, plain human academic writing while keeping EVERY fact intact (~{word_budget_hint}, 2–3 paragraphs).

Target Tone: {tone} ({tone_rules})

Fixes required:
1. Merge choppy short sentences into 10–14 varied sentences (mix two brief 5–8 word sentences with longer 20–32 word sentences joined by "because", "so", "when", "yet", or "though").
2. Delete EVERY trailing ", -ing" or ", which" tail at sentence ends (", allowing...", ", giving...", ", which raises...") and remove any 3-item "A, B, and C" lists.
3. Replace preachy essay openers/closers ("AI systems are embedded...", "AI is now a core part...", "must balance...", "remains essential", "ensures that AI supports rather than replaces...") with concrete everyday openings ("Adaptive software adjusts...", "Automated grading...") and descriptive phrasing ("nobody has agreed on one set of privacy rules yet", "faculty still review the output so software stays an assistant"), ending cleanly without a wrap-up summary sentence.
4. Strictly avoid all banned AI clichés: {banned_phrases}
5. Output ONLY the revised text.

Draft:
{draft_text}"""


def normalize_tone(tone: str) -> str:
    """Resolve a user-supplied tone name to one of the canonical tone keys."""
    cleaned = (tone or "Academic").strip().lower()
    for valid in VALID_TONES:
        if valid.lower() == cleaned:
            return valid
    raise ValueError(f"Unsupported tone '{tone}'. Expected one of: {', '.join(VALID_TONES)}.")


def format_banned_phrases(phrases: Iterable[str] | None = None) -> str:
    """Format the banned phrase list for inclusion inside LLM prompts."""
    items = list(config.BANNED_AI_PHRASES if phrases is None else phrases)
    return ", ".join(items)


def build_deconstruct_prompt(section_text: str) -> str:
    """Build the deconstruction prompt for a 300–500 word section."""
    if not section_text or not section_text.strip():
        raise ValueError("section_text must be non-empty.")
    return SECTION_DECONSTRUCT_PROMPT.format(section_text=section_text.strip())


def build_restructure_prompt(
    notes: str,
    tone: str = "Academic",
    banned_phrases: Iterable[str] | None = None,
    target_words: int | None = None,
) -> str:
    """Build the multi-paragraph restructuring prompt from raw bullet notes."""
    if not notes or not notes.strip():
        raise ValueError("notes must be non-empty.")
    canonical_tone = normalize_tone(tone)
    if target_words and target_words > 0:
        low = max(40, int(target_words * 0.85))
        high = int(target_words * 1.15)
        word_budget_hint = f"{low}–{high} words"
    else:
        word_budget_hint = "the full detail of all bullet notes"
    return RESTRUCTURE_PROMPT.format(
        tone=canonical_tone,
        tone_rules=TONE_GUIDANCE[canonical_tone],
        word_budget_hint=word_budget_hint,
        banned_phrases=format_banned_phrases(banned_phrases),
        notes=notes.strip(),
    )


def build_adversarial_retry_prompt(
    draft_text: str,
    ai_score: float | None = None,
    tone: str = "Academic",
    detector_breakdown: str | None = None,
    banned_phrases: Iterable[str] | None = None,
    target_words: int | None = None,
) -> str:
    """Build the adversarial retry prompt when the detector ensemble flags a draft."""
    if not draft_text or not draft_text.strip():
        raise ValueError("draft_text must be non-empty.")
    canonical_tone = normalize_tone(tone)

    if detector_breakdown:
        ai_score_summary = detector_breakdown.strip()
    elif ai_score is not None:
        ai_score_summary = f"{ai_score:.1f}%"
    else:
        ai_score_summary = "elevated"

    ref_words = target_words or len(draft_text.split())
    low = max(40, int(ref_words * 0.85))
    high = int(ref_words * 1.15)
    word_budget_hint = f"{low}–{high} words"

    return ADVERSARIAL_RETRY_PROMPT.format(
        ai_score_summary=ai_score_summary,
        tone=canonical_tone,
        tone_rules=TONE_GUIDANCE[canonical_tone],
        word_budget_hint=word_budget_hint,
        banned_phrases=format_banned_phrases(banned_phrases),
        draft_text=draft_text.strip(),
    )
