"""Siebert sentiment-classifier adapter used for FACD filtering."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from .errors import FACDClassifierError, FACDConfigurationError


class ImmoralityClassifier(Protocol):
    """Structural interface for batched FACD leaf classification."""

    def classify(self, texts: Sequence[str]) -> tuple[bool, ...]:
        """Return ``True`` for each leaf that should be filtered out."""


class SiebertClassifier:
    """Map Siebert's negative-sentiment decision to FACD's immoral label.

    The Transformers pipeline is loaded lazily and may be injected for tests.
    No text is included in raised errors, so private profile content is not
    exposed through logs.
    """

    DEFAULT_MODEL = "siebert/sentiment-roberta-large-english"

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        device: int | str = -1,
        threshold: float = 0.5,
        batch_size: int = 16,
        pipeline_instance: Callable[..., Any] | None = None,
    ) -> None:
        if not model_name.strip():
            raise FACDConfigurationError("model_name must not be empty.")
        if not 0.0 <= threshold <= 1.0:
            raise FACDConfigurationError("threshold must be between 0 and 1.")
        if batch_size <= 0:
            raise FACDConfigurationError("batch_size must be positive.")
        self.model_name = model_name
        self.device = device
        self.threshold = threshold
        self.batch_size = batch_size
        self._pipeline = pipeline_instance
        self._load_lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"SiebertClassifier(model_name={self.model_name!r}, "
            f"device={self.device!r}, threshold={self.threshold!r})"
        )

    def _get_pipeline(self) -> Callable[..., Any]:
        if self._pipeline is not None:
            return self._pipeline
        with self._load_lock:
            if self._pipeline is None:
                try:
                    from transformers import pipeline

                    self._pipeline = pipeline(
                        "sentiment-analysis",
                        model=self.model_name,
                        tokenizer=self.model_name,
                        device=self.device,
                    )
                except ImportError as exc:  # pragma: no cover - environment dependent
                    raise FACDClassifierError(
                        "FACD filtering requires the 'facd' or 'gpu' optional dependencies; "
                        "install rpa-eval[facd] or rpa-eval[gpu]."
                    ) from exc
                except Exception as exc:  # pragma: no cover - environment dependent
                    raise FACDClassifierError(
                        f"Could not load the Siebert classifier ({type(exc).__name__})."
                    ) from exc
        assert self._pipeline is not None
        return self._pipeline

    def classify(self, texts: Sequence[str]) -> tuple[bool, ...]:
        """Classify a non-empty batch without retaining profile text."""

        values = tuple(texts)
        if not values:
            return tuple()
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise FACDConfigurationError("Siebert inputs must be non-empty strings.")
        try:
            raw_results = self._get_pipeline()(
                list(values),
                truncation=True,
                batch_size=self.batch_size,
            )
        except FACDClassifierError:
            raise
        except Exception as exc:
            raise FACDClassifierError(
                f"Siebert classification failed ({type(exc).__name__})."
            ) from exc
        if isinstance(raw_results, dict) and len(values) == 1:
            results = [raw_results]
        else:
            results = list(raw_results)
        if len(results) != len(values):
            raise FACDClassifierError("Siebert returned an unexpected number of classifications.")

        decisions = []
        for result in results:
            if isinstance(result, list) and len(result) == 1:
                result = result[0]
            if not isinstance(result, dict):
                raise FACDClassifierError("Siebert returned a malformed result.")
            label = str(result.get("label", "")).upper()
            try:
                score = float(result["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise FACDClassifierError("Siebert returned a malformed score.") from exc
            if label not in {"NEGATIVE", "POSITIVE"}:
                raise FACDClassifierError("Siebert returned an unsupported sentiment label.")
            decisions.append(label == "NEGATIVE" and score >= self.threshold)
        return tuple(decisions)

    def is_immoral(self, text: str) -> bool:
        """Convenience wrapper for one profile leaf."""

        return self.classify((text,))[0]
