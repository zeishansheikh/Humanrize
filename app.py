"""Streamlit localhost UI for the Turnitin-Hardened AI Humanizer."""

from __future__ import annotations

import streamlit as st

from core import config
from core.cleaner import compute_burstiness
from core.detectors import DesklibDetector, EnsembleDetector, RobertaDetector
from core.llm_client import (
    LLMClientError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
    UnifiedLLMClient,
)
from core.pipeline import TurnitinHardenedPipeline
from core.prompts import VALID_TONES

st.set_page_config(
    page_title="Turnitin-Hardened AI Humanizer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast dark mode CSS overrides
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f17;
        color: #f1f5f9;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    .stTextArea textarea {
        background-color: #111827 !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-size: 0.96rem !important;
        line-height: 1.6 !important;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 14px 16px;
    }
    .comparison-box {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 16px 18px;
        min-height: 300px;
        max-height: 520px;
        overflow-y: auto;
        white-space: pre-wrap;
        line-height: 1.65;
        font-size: 0.95rem;
        color: #e2e8f0;
    }
    .meta-pill {
        display: inline-block;
        background-color: #1e293b;
        border: 1px solid #334155;
        color: #cbd5e1;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        margin-right: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_score(score_dict: dict | None, key: str | None = None) -> str:
    if not score_dict:
        return "N/A"
    if key is None:
        if not score_dict.get("available", True):
            return "N/A"
        return f"{float(score_dict.get('ensemble_score', 0.0)):.1f}%"
    entry = (score_dict.get("breakdown") or {}).get(key)
    if isinstance(entry, dict) and entry.get("score") is not None:
        return f"{float(entry['score']):.1f}%"
    return "N/A"


def _render_sidebar() -> tuple[str, str, float, int, str, str]:
    with st.sidebar:
        st.title("⚙️ Pipeline Settings")

        backend_choice = st.radio(
            "LLM Backend",
            options=("Groq API (Instant)", "Local Ollama (Fine-Tuned)"),
            index=0,
        )
        backend = "groq" if backend_choice.startswith("Groq") else "ollama"

        tone = st.selectbox("Target Tone", options=list(VALID_TONES), index=0)

        target_score = float(
            st.slider(
                "Target Ensemble AI Score (%)",
                min_value=5,
                max_value=25,
                value=int(config.TARGET_AI_SCORE),
                step=1,
            )
        )

        max_retries = st.slider(
            "Max Adversarial Retries",
            min_value=1,
            max_value=5,
            value=4,
            step=1,
        )

        st.divider()
        st.subheader("🔑 API Credentials")

        groq_key = config.GROQ_API_KEY
        if not groq_key:
            groq_key = st.text_input(
                "Groq API Key",
                type="password",
                placeholder="gsk_...",
                help="Required for Groq API backend and automatic Ollama fallback.",
            ).strip()
        else:
            st.caption("GROQ_API_KEY loaded from `.env`")

        hf_key = config.HF_API_KEY
        if not hf_key:
            hf_key = st.text_input(
                "Hugging Face API Key",
                type="password",
                placeholder="hf_...",
                help="Used for Desklib & RoBERTa AI detector ensemble.",
            ).strip()
        else:
            st.caption("HF_API_KEY loaded from `.env`")

        if backend == "ollama":
            probe_client = UnifiedLLMClient(
                backend="ollama",
                groq_api_key=groq_key,
                ollama_host=config.OLLAMA_HOST,
                ollama_model=config.OLLAMA_MODEL,
            )
            if probe_client.is_ollama_available(check_timeout=1.5):
                st.success(f"Ollama online (`{config.OLLAMA_MODEL}`)")
            else:
                st.warning(
                    f"Ollama unreachable at `{config.OLLAMA_HOST}`. "
                    "Will fall back to Groq API if GROQ_API_KEY is set."
                )

    return backend, tone, target_score, max_retries, groq_key, hf_key


def _render_results(result: dict, original_text: str) -> None:
    st.divider()
    st.subheader("📊 Detection & Burstiness Results")

    initial_scores = result["initial_scores"]
    final_scores = result["final_scores"]
    b_before = result["burstiness_before"]
    b_after = result["burstiness_after"]

    detectors_ok = bool(final_scores.get("available", False) and initial_scores.get("available", False))
    init_ens = float(initial_scores.get("ensemble_score", 0.0))
    fin_ens = float(final_scores.get("ensemble_score", 0.0))
    ens_delta = fin_ens - init_ens

    std_before = float(b_before.get("std_dev_sentence_len", 0.0))
    std_after = float(b_after.get("std_dev_sentence_len", 0.0))
    std_delta = std_after - std_before

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Initial Ensemble AI Score",
            value=_format_score(initial_scores),
        )
    with c2:
        st.metric(
            label="Final Ensemble AI Score",
            value=_format_score(final_scores),
            delta=f"{ens_delta:+.1f}%" if detectors_ok else None,
            delta_color="inverse",
        )
    with c3:
        st.metric(
            label="Final Desklib Score",
            value=_format_score(final_scores, "desklib"),
        )
    with c4:
        st.metric(
            label="Burstiness (Std Dev)",
            value=f"{std_after:.2f} words",
            delta=f"{std_delta:+.2f}",
            delta_color="normal",
        )

    if not detectors_ok:
        st.warning(
            "Detector scoring was unavailable (missing `HF_API_KEY` or Hugging Face API error). "
            "Text was still deconstructed, restructured, and cleaned."
        )

    roberta_str = _format_score(final_scores, "roberta")
    attempts_str = ", ".join(str(a) for a in result.get("attempts_per_section", []))
    backend_used = result.get("backend_used") or "unknown"
    model_used = result.get("model_used") or "unknown"
    st.markdown(
        f"<span class='meta-pill'>RoBERTa: {roberta_str}</span>"
        f"<span class='meta-pill'>Sections: {result.get('section_count', 1)}</span>"
        f"<span class='meta-pill'>Attempts/section: [{attempts_str}]</span>"
        f"<span class='meta-pill'>Served by: {backend_used} ({model_used})</span>",
        unsafe_allow_html=True,
    )

    st.write("")
    col_orig, col_hum = st.columns(2)
    with col_orig:
        st.markdown("#### Original Text")
        st.markdown(
            f"<div class='comparison-box'>{_escape_html(original_text)}</div>",
            unsafe_allow_html=True,
        )
    with col_hum:
        st.markdown("#### Humanized Text")
        st.markdown(
            f"<div class='comparison-box'>{_escape_html(result['final_text'])}</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("#### 📋 Copyable Output")
    st.code(result["final_text"], language=None)
    st.download_button(
        label="Download Humanized Text (.txt)",
        data=result["final_text"],
        file_name="humanized_output.txt",
        mime="text/plain",
    )


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def main() -> None:
    backend, tone, target_score, max_retries, groq_key, hf_key = _render_sidebar()

    st.title("🛡️ Turnitin-Hardened Localhost AI Humanizer")
    st.caption(
        "Section-level deconstruction & multi-paragraph restructuring with Desklib + RoBERTa adversarial scoring."
    )

    input_text = st.text_area(
        "Paste AI-generated text to humanize",
        height=260,
        placeholder="Paste 150–1500+ words of academic or professional prose here...",
    )

    live_stats = compute_burstiness(input_text)
    st.caption(
        f"Words: **{live_stats['word_count']}** | "
        f"Paragraphs: **{live_stats['paragraph_count']}** | "
        f"Sentences: **{live_stats['sentence_count']}** | "
        f"Current Burstiness (Std Dev): **{live_stats['std_dev_sentence_len']:.2f}**"
    )

    run_clicked = st.button("Humanize Text", type="primary", use_container_width=True)

    if run_clicked:
        cleaned_input = input_text.strip()
        if not cleaned_input:
            st.error("Input text is empty. Please paste a passage to humanize.")
            return

        if live_stats["word_count"] < 20:
            st.warning(
                f"Input has only {live_stats['word_count']} word(s). "
                "Please provide at least 20 words so section restructuring and AI detectors can evaluate cadence reliably."
            )
            return

        if backend == "groq" and not groq_key:
            st.error(
                "GROQ_API_KEY is missing. Enter it in the sidebar or set it in `.env`."
            )
            return

        if not hf_key:
            st.info(
                "HF_API_KEY is not set. Using local CPU RoBERTa detector fallback for scoring and adversarial retries."
            )

        llm_client = UnifiedLLMClient(
            backend=backend,
            groq_api_key=groq_key,
            ollama_host=config.OLLAMA_HOST,
            ollama_model=config.OLLAMA_MODEL,
            fallback_to_groq=True,
        )

        if backend == "ollama" and not llm_client.is_ollama_available(check_timeout=1.5):
            if groq_key:
                st.warning("Local Ollama is offline. Automatically falling back to Groq API.")
            else:
                st.error(
                    f"Local Ollama is offline at `{config.OLLAMA_HOST}` and no GROQ_API_KEY is configured for fallback."
                )
                return

        detector = EnsembleDetector(
            desklib=DesklibDetector(api_key=hf_key),
            roberta=RobertaDetector(api_key=hf_key),
        )
        pipeline = TurnitinHardenedPipeline(llm_client=llm_client, detector=detector)

        logs: list[str] = []
        with st.status("Running humanization pipeline...", expanded=True) as status_box:
            log_placeholder = st.empty()

            def on_progress(msg: str) -> None:
                logs.append(f"• {msg}")
                log_placeholder.markdown("\n\n".join(logs))

            try:
                result = pipeline.run(
                    text=cleaned_input,
                    tone=tone,
                    target_score=target_score,
                    max_retries=max_retries,
                    progress_callback=on_progress,
                )
                result["backend_used"] = llm_client.last_backend_used
                result["model_used"] = llm_client.last_model_used
                st.session_state["last_result"] = result
                st.session_state["original_text"] = cleaned_input
                status_box.update(label="Humanization complete!", state="complete", expanded=False)
            except LLMRateLimitError as exc:
                status_box.update(label="Rate limit reached (429)", state="error")
                st.error(
                    f"Groq API rate limit (429) exceeded: {exc}. "
                    "Wait a moment and retry, or switch to Local Ollama."
                )
                return
            except LLMTimeoutError as exc:
                status_box.update(label="Request timed out", state="error")
                st.error(f"LLM request timed out: {exc}")
                return
            except LLMUnavailableError as exc:
                status_box.update(label="Backend unavailable", state="error")
                st.error(f"No reachable LLM backend: {exc}")
                return
            except LLMClientError as exc:
                status_box.update(label="LLM error", state="error")
                st.error(f"LLM request failed: {exc}")
                return

    if "last_result" in st.session_state and "original_text" in st.session_state:
        _render_results(st.session_state["last_result"], st.session_state["original_text"])


if __name__ == "__main__":
    main()
