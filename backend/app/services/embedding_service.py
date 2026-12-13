"""Provider-independent embedding operations and the Gemini API adapter."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMENSIONS = 768


class EmbeddingError(RuntimeError):
    """Base exception for embedding configuration, provider, and output errors."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when required embedding configuration is missing or invalid."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when the configured embedding provider cannot return a result."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when a provider returns vectors that cannot be used safely."""


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str = DEFAULT_EMBEDDING_MODEL
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_environment(cls) -> EmbeddingSettings:
        model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        if not model:
            raise EmbeddingConfigurationError("EMBEDDING_MODEL must not be empty")

        raw_dimensions = os.getenv(
            "EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS)
        )
        try:
            dimensions = int(raw_dimensions)
        except (TypeError, ValueError):
            raise EmbeddingConfigurationError(
                "EMBEDDING_DIMENSIONS must be a positive integer"
            ) from None
        if dimensions <= 0:
            raise EmbeddingConfigurationError(
                "EMBEDDING_DIMENSIONS must be a positive integer"
            )

        return cls(
            model=model,
            dimensions=dimensions,
            api_key=os.getenv("GEMINI_API_KEY"),
        )


class EmbeddingProvider(Protocol):
    """Provider port; implementations return one raw vector per input text."""

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def embed_query(self, text: str) -> Sequence[float]: ...


class GeminiEmbeddingProvider:
    """Gemini adapter using task types suited to retrieval indexing and search."""

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        *,
        api_key: str | None = None,
        client: object | None = None,
    ) -> None:
        self.settings = settings or EmbeddingSettings.from_environment()
        self._api_key = api_key if api_key is not None else self.settings.api_key
        self._client = client

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> Sequence[float]:
        vectors = self._embed([text], task_type="RETRIEVAL_QUERY")
        if len(vectors) != 1:
            raise EmbeddingProviderError(
                "Embedding provider returned an invalid result"
            )
        return vectors[0]

    def _embed(
        self, texts: Sequence[str], *, task_type: str
    ) -> Sequence[Sequence[float]]:
        if not texts:
            return []
        client = self._get_client()
        try:
            from google.genai import types

            config = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.settings.dimensions,
            )
            response = client.models.embed_content(
                model=self.settings.model,
                contents=list(texts),
                config=config,
            )
            return [embedding.values for embedding in response.embeddings]
        except ImportError:
            raise EmbeddingConfigurationError(
                "The google-genai dependency is not installed"
            ) from None
        except Exception:  # noqa: BLE001 - sanitize all third-party SDK failures
            # SDK exceptions can contain request details. Do not propagate or log them.
            raise EmbeddingProviderError("Embedding provider request failed") from None

    def _get_client(self) -> object:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise EmbeddingConfigurationError("GEMINI_API_KEY is not configured")
        try:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
            return self._client
        except ImportError:
            raise EmbeddingConfigurationError(
                "The google-genai dependency is not installed"
            ) from None
        except Exception:  # noqa: BLE001 - do not expose SDK initialization details
            raise EmbeddingProviderError(
                "Embedding provider initialization failed"
            ) from None


class EmbeddingService:
    """Validate and normalize vectors returned by any compatible provider."""

    def __init__(
        self,
        provider: EmbeddingProvider | None = None,
        *,
        settings: EmbeddingSettings | None = None,
    ) -> None:
        self.settings = settings or EmbeddingSettings.from_environment()
        self.provider = provider or GeminiEmbeddingProvider(self.settings)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.provider.embed_documents(texts)
        if len(vectors) != len(texts):
            raise EmbeddingValidationError(
                "Embedding provider returned a different number of vectors than inputs"
            )
        return [self._normalize(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self._normalize(self.provider.embed_query(text))

    def _normalize(self, vector: Sequence[float]) -> list[float]:
        if isinstance(vector, (str, bytes)) or len(vector) != self.settings.dimensions:
            raise EmbeddingValidationError(
                f"Embedding must contain exactly {self.settings.dimensions} values"
            )

        values: list[float] = []
        for value in vector:
            if isinstance(value, bool):
                raise EmbeddingValidationError("Embedding contains an invalid value")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise EmbeddingValidationError(
                    "Embedding contains an invalid value"
                ) from None
            if not math.isfinite(number):
                raise EmbeddingValidationError("Embedding contains a non-finite value")
            values.append(number)

        norm = math.hypot(*values)
        if not math.isfinite(norm) or norm == 0.0:
            raise EmbeddingValidationError("Embedding must have a finite non-zero norm")
        return [value / norm for value in values]
