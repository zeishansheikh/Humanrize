"""Unified LLM client supporting local Ollama and Groq API with automatic fallback."""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import requests
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    Groq,
    RateLimitError,
)

from core import config

logger = logging.getLogger(__name__)


class LLMClientError(Exception):
    """Base exception for UnifiedLLMClient failures."""


class LLMRateLimitError(LLMClientError):
    """Raised when rate limits (HTTP 429) persist after retries."""


class LLMTimeoutError(LLMClientError):
    """Raised when an LLM request times out after retries."""


class LLMUnavailableError(LLMClientError):
    """Raised when no configured LLM backend is reachable or authorized."""


class LLMModelNotFoundError(LLMClientError):
    """Raised when the requested model does not exist on the target backend (HTTP 404)."""


@dataclass(frozen=True)
class LLMResponse:
    """Structured response metadata returned by chat_with_metadata."""

    content: str
    backend: str
    model: str
    used_fallback: bool = False


class UnifiedLLMClient:
    """Unified chat client for local Ollama (`/api/chat`) and Groq API.

    When configured for Ollama (or ``auto``), unreachable/timed-out local requests
    automatically fall back to the Groq API if ``fallback_to_groq`` is enabled.
    Rate limits (HTTP 429) and transient timeouts are retried with exponential
    backoff, and Groq rate limits can step down from the primary model to the
    configured fallback model.
    """

    def __init__(
        self,
        backend: str = "auto",
        groq_api_key: str | None = None,
        groq_model: str = config.GROQ_MODEL,
        fallback_groq_model: str = config.FALLBACK_GROQ_MODEL,
        ollama_host: str = config.OLLAMA_HOST,
        ollama_model: str = config.OLLAMA_MODEL,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        fallback_to_groq: bool = True,
    ) -> None:
        normalized_backend = backend.strip().lower()
        if normalized_backend not in {"auto", "ollama", "groq"}:
            raise ValueError(
                f"Unsupported backend '{backend}'. Expected one of: 'auto', 'ollama', 'groq'."
            )

        self.backend = normalized_backend
        self.groq_api_key = (
            groq_api_key
            if groq_api_key is not None
            else (config.GROQ_API_KEY or os.getenv("GROQ_API_KEY", ""))
        ).strip()
        self.groq_model = groq_model
        self.fallback_groq_model = fallback_groq_model
        self.ollama_host = ollama_host.rstrip("/")
        self.ollama_model = ollama_model
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_base_delay = max(0.1, retry_base_delay)
        self.fallback_to_groq = fallback_to_groq

        self._groq_client: Groq | None = None
        self._resolved_groq_model: str | None = None
        self._ollama_unreachable: bool = False
        self.last_backend_used: str | None = None
        self.last_model_used: str | None = None

    def _get_groq_client(self) -> Groq:
        """Lazily initialize and return the Groq SDK client."""
        if not self.groq_api_key:
            raise LLMUnavailableError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file or environment."
            )
        if self._groq_client is None:
            self._groq_client = Groq(
                api_key=self.groq_api_key,
                timeout=self.timeout,
                max_retries=0,  # Managed explicitly for deterministic 429/timeout handling.
            )
        return self._groq_client

    def is_ollama_available(self, check_timeout: float = 2.0) -> bool:
        """Return True if the local Ollama server responds to `/api/tags`."""
        try:
            response = requests.get(
                f"{self.ollama_host}/api/tags",
                timeout=check_timeout,
            )
            return response.status_code == 200
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        model: str | None = None,
        backend: str | None = None,
    ) -> str:
        """Send chat messages to the selected backend and return assistant text."""
        result = self.chat_with_metadata(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            model=model,
            backend=backend,
        )
        return result.content

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        model: str | None = None,
        backend: str | None = None,
    ) -> str:
        """Convenience wrapper around `chat` for single-turn prompt generation."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            model=model,
            backend=backend,
        )

    def chat_with_metadata(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        model: str | None = None,
        backend: str | None = None,
    ) -> LLMResponse:
        """Send chat messages and return both content and backend/model metadata."""
        if not messages:
            raise ValueError("messages must be a non-empty list of role/content dicts.")

        target_backend = (backend or self.backend).strip().lower()
        if target_backend not in {"auto", "ollama", "groq"}:
            raise ValueError(
                f"Unsupported backend '{target_backend}'. Expected one of: 'auto', 'ollama', 'groq'."
            )

        if target_backend == "groq" or (
            target_backend == "auto" and self._ollama_unreachable and self.groq_api_key
        ):
            return self._call_groq_with_fallback(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                model=None if target_backend == "auto" else model,
                used_fallback=(target_backend == "auto" and self._ollama_unreachable),
            )

        # For 'ollama' or 'auto', attempt local Ollama first.
        try:
            response = self._call_ollama(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                model=model or self.ollama_model,
            )
            self._ollama_unreachable = False
            self.last_backend_used = response.backend
            self.last_model_used = response.model
            return response
        except (LLMUnavailableError, LLMTimeoutError, LLMClientError) as exc:
            should_fallback = self.fallback_to_groq or target_backend == "auto"
            if not should_fallback:
                raise
            if not self.groq_api_key:
                raise LLMUnavailableError(
                    f"Ollama failed ({exc}) and GROQ_API_KEY is not set for fallback."
                ) from exc

            if isinstance(exc, LLMUnavailableError):
                self._ollama_unreachable = True
            logger.warning("Ollama unavailable (%s). Falling back to Groq API.", exc)
            groq_model = self.groq_model if target_backend == "auto" else (model or self.groq_model)
            if groq_model == self.ollama_model:
                groq_model = self.groq_model
            return self._call_groq_with_fallback(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                model=groq_model,
                used_fallback=True,
            )

    def _call_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        model: str,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
    ) -> LLMResponse:
        """Invoke local Ollama `/api/chat` with retry handling for 429 and timeouts."""
        url = f"{self.ollama_host}/api/chat"
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if top_p is not None:
            options["top_p"] = top_p
        if frequency_penalty is not None:
            options["frequency_penalty"] = frequency_penalty

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout)
            except requests.ConnectionError as exc:
                raise LLMUnavailableError(
                    f"Could not connect to Ollama at {self.ollama_host}: {exc}"
                ) from exc
            except requests.Timeout as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt)
                    continue
                raise LLMTimeoutError(
                    f"Ollama request timed out after {self.timeout}s ({self.max_retries} attempts)."
                ) from exc
            except requests.RequestException as exc:
                raise LLMClientError(f"Ollama HTTP request failed: {exc}") from exc

            if resp.status_code == 429:
                last_exc = LLMRateLimitError("Ollama returned HTTP 429 Too Many Requests.")
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt, retry_after=resp.headers.get("Retry-After"))
                    continue
                raise last_exc

            if resp.status_code == 404:
                raise LLMUnavailableError(
                    f"Ollama model '{model}' or endpoint not found at {url} (HTTP 404)."
                )

            if resp.status_code >= 500:
                last_exc = LLMUnavailableError(
                    f"Ollama server error (HTTP {resp.status_code}): {resp.text[:200]}"
                )
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt)
                    continue
                raise last_exc

            if not resp.ok:
                raise LLMClientError(
                    f"Ollama request failed with HTTP {resp.status_code}: {resp.text[:300]}"
                )

            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMClientError(f"Ollama returned invalid JSON: {exc}") from exc

            content = (data.get("message") or {}).get("content", "")
            if not isinstance(content, str) or not content.strip():
                raise LLMClientError("Ollama returned an empty response.")

            return LLMResponse(
                content=content.strip(),
                backend="ollama",
                model=model,
                used_fallback=False,
            )

        raise LLMClientError(f"Ollama request failed: {last_exc}")

    def _resolve_available_groq_model(self, exclude_model: str | None = None) -> str | None:
        """Pick an accessible Groq chat model when the configured model is unavailable."""
        client = self._get_groq_client()
        try:
            models = client.models.list()
            available_ids = {m.id for m in models.data if getattr(m, "id", None)}
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Could not list Groq models: %s", exc)
            return None

        if exclude_model:
            available_ids.discard(exclude_model)

        for candidate in config.GROQ_FALLBACK_CANDIDATES:
            if candidate in available_ids:
                return candidate

        # Ignore audio, TTS, and prompt-guard models when selecting a general chat fallback
        for model_id in sorted(available_ids):
            lowered = model_id.lower()
            if any(skip in lowered for skip in ("whisper", "orpheus", "guard", "safeguard")):
                continue
            return model_id
        return None

    def _call_groq_with_fallback(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        model: str | None,
        used_fallback: bool,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
    ) -> LLMResponse:
        """Invoke Groq chat completions, handling 404 model discovery and 429 fallbacks."""
        primary_model = model or self._resolved_groq_model or self.groq_model
        try:
            response = self._call_groq(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                model=primary_model,
                used_fallback=used_fallback,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
            )
            self.last_backend_used = response.backend
            self.last_model_used = response.model
            return response
        except LLMModelNotFoundError:
            resolved = self._resolve_available_groq_model(exclude_model=primary_model)
            if not resolved:
                raise
            logger.warning(
                "Groq model '%s' not accessible (404). Switching to available model '%s'.",
                primary_model,
                resolved,
            )
            self._resolved_groq_model = resolved
            response = self._call_groq(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                model=resolved,
                used_fallback=True,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
            )
            self.last_backend_used = response.backend
            self.last_model_used = response.model
            return response
        except LLMRateLimitError:
            fallback_model = self.fallback_groq_model
            if fallback_model and primary_model != fallback_model:
                try:
                    logger.warning(
                        "Groq model '%s' hit rate limit (429). Falling back to '%s'.",
                        primary_model,
                        fallback_model,
                    )
                    response = self._call_groq(
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        model=fallback_model,
                        used_fallback=True,
                        top_p=top_p,
                        frequency_penalty=frequency_penalty,
                    )
                    self.last_backend_used = response.backend
                    self.last_model_used = response.model
                    return response
                except LLMModelNotFoundError:
                    resolved = self._resolve_available_groq_model(exclude_model=primary_model)
                    if resolved:
                        response = self._call_groq(
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            model=resolved,
                            used_fallback=True,
                            top_p=top_p,
                            frequency_penalty=frequency_penalty,
                        )
                        self.last_backend_used = response.backend
                        self.last_model_used = response.model
                        return response
                    raise
            raise

    def _call_groq(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        model: str,
        used_fallback: bool,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
    ) -> LLMResponse:
        """Invoke Groq chat completions API with retry handling for 429 and timeouts."""
        client = self._get_groq_client()
        last_exc: Exception | None = None

        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            request_kwargs["top_p"] = top_p
        if frequency_penalty is not None:
            request_kwargs["frequency_penalty"] = frequency_penalty

        for attempt in range(self.max_retries):
            try:
                completion = client.chat.completions.create(**request_kwargs)
                content = completion.choices[0].message.content or ""
                if not content.strip():
                    last_exc = LLMClientError(f"Groq model '{model}' returned an empty response.")
                    if attempt < self.max_retries - 1:
                        self._sleep_with_backoff(attempt)
                        continue
                    raise last_exc
                return LLMResponse(
                    content=content.strip(),
                    backend="groq",
                    model=model,
                    used_fallback=used_fallback,
                )
            except RateLimitError as exc:
                last_exc = exc
                retry_after = self._extract_retry_after(exc)
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt, retry_after=retry_after, is_rate_limit=True)
                    continue
                raise LLMRateLimitError(
                    f"Groq API rate limit (429) exceeded for model '{model}' after "
                    f"{self.max_retries} attempts."
                ) from exc
            except APITimeoutError as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt)
                    continue
                raise LLMTimeoutError(
                    f"Groq API request timed out after {self.timeout}s ({self.max_retries} attempts)."
                ) from exc
            except APIConnectionError as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    self._sleep_with_backoff(attempt)
                    continue
                raise LLMUnavailableError(f"Could not reach Groq API: {exc}") from exc
            except APIStatusError as exc:
                if exc.status_code == 429:
                    last_exc = exc
                    retry_after = self._extract_retry_after(exc)
                    if attempt < self.max_retries - 1:
                        self._sleep_with_backoff(attempt, retry_after=retry_after, is_rate_limit=True)
                        continue
                    raise LLMRateLimitError(
                        f"Groq API rate limit (429) exceeded for model '{model}'."
                    ) from exc
                if exc.status_code == 404:
                    raise LLMModelNotFoundError(
                        f"Groq model '{model}' was not found or is not accessible (HTTP 404)."
                    ) from exc
                if exc.status_code in {401, 403}:
                    raise LLMUnavailableError(
                        f"Groq API authentication/authorization failed (HTTP {exc.status_code})."
                    ) from exc
                if exc.status_code >= 500 and attempt < self.max_retries - 1:
                    last_exc = exc
                    self._sleep_with_backoff(attempt)
                    continue
                raise LLMClientError(
                    f"Groq API error (HTTP {exc.status_code}): {exc}"
                ) from exc
            except APIError as exc:
                raise LLMClientError(f"Groq API error: {exc}") from exc

        raise LLMClientError(f"Groq API request failed: {last_exc}")

    @staticmethod
    def _extract_retry_after(exc: APIStatusError) -> str | None:
        """Read Retry-After header from a Groq APIStatusError if present."""
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers:
            return headers.get("retry-after") or headers.get("Retry-After")
        return None

    def _sleep_with_backoff(
        self,
        attempt: int,
        retry_after: str | None = None,
        is_rate_limit: bool = False,
    ) -> None:
        """Sleep using Retry-After when available, otherwise exponential backoff with jitter."""
        delay: float | None = None
        if retry_after is not None:
            try:
                delay = max(0.1, float(retry_after))
            except ValueError:
                delay = None

        if delay is None:
            multiplier = (3**attempt) if is_rate_limit else (2**attempt)
            base = (self.retry_base_delay * 3.0) if (is_rate_limit and self.retry_base_delay >= 1.0) else self.retry_base_delay
            delay = min(30.0, base * multiplier + random.uniform(0.0, 0.5))

        logger.debug("Retrying LLM request in %.2fs (attempt %d)...", delay, attempt + 1)
        time.sleep(delay)
