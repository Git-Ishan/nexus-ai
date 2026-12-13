import inspect
import math

import pytest
from google.genai import types
from google.genai.models import Models

from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    EmbeddingService,
    EmbeddingSettings,
    EmbeddingValidationError,
    GeminiEmbeddingProvider,
)


class FakeProvider:
    def __init__(self, documents=None, query=None):
        self.documents = documents or []
        self.query = query or []
        self.document_inputs = None
        self.query_input = None

    def embed_documents(self, texts):
        self.document_inputs = list(texts)
        return self.documents

    def embed_query(self, text):
        self.query_input = text
        return self.query


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.models = self
        self.call = None

    def embed_content(self, **kwargs):
        self.call = kwargs
        if self.error:
            raise self.error
        return self.response


def settings(dimensions=2, model="gemini-embedding-001", api_key="test-key"):
    return EmbeddingSettings(model=model, dimensions=dimensions, api_key=api_key)


def test_gemini_uses_document_retrieval_task_and_configured_dimensions():
    client = FakeClient(
        response=types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[3, 4])]
        )
    )
    provider = GeminiEmbeddingProvider(settings(), client=client)

    result = provider.embed_documents(["chunk text"])

    assert result == [[3, 4]]
    assert client.call["model"] == "gemini-embedding-001"
    assert client.call["contents"] == ["chunk text"]
    assert isinstance(client.call["config"], types.EmbedContentConfig)
    assert client.call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert client.call["config"].output_dimensionality == 2


def test_gemini_uses_query_retrieval_task():
    client = FakeClient(
        response=types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[1, 0])]
        )
    )
    provider = GeminiEmbeddingProvider(settings(), client=client)

    assert provider.embed_query("search question") == [1, 0]
    assert client.call["contents"] == ["search question"]
    assert client.call["config"].task_type == "RETRIEVAL_QUERY"


def test_adapter_call_shape_matches_installed_google_genai_sdk():
    parameters = inspect.signature(Models.embed_content).parameters
    assert {"model", "contents", "config"}.issubset(parameters)

    client = FakeClient(
        response=types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[3.0] + [0.0] * 767)]
        )
    )
    sdk_settings = EmbeddingSettings(dimensions=768)
    service = EmbeddingService(
        GeminiEmbeddingProvider(sdk_settings, client=client), settings=sdk_settings
    )

    vector = service.embed_documents(["chunk"])[0]
    assert vector == pytest.approx([1.0] + [0.0] * 767)
    assert isinstance(client.call["config"], types.EmbedContentConfig)
    assert client.call["config"].output_dimensionality == 768


def test_embedding_configuration_reads_model_and_dimensions(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "configured-model")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
    configured = EmbeddingSettings.from_environment()
    assert configured.model == "configured-model"
    assert configured.dimensions == 768


def test_default_dimension_is_768(monkeypatch):
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    assert EmbeddingSettings.from_environment().dimensions == 768


def test_service_normalizes_vectors_consistently():
    service = EmbeddingService(
        FakeProvider(documents=[[3, 4]], query=[3, 4]), settings=settings()
    )

    document_vector = service.embed_documents(["chunk"])[0]
    query_vector = service.embed_query("question")

    assert document_vector == pytest.approx([0.6, 0.8])
    assert query_vector == pytest.approx([0.6, 0.8])
    assert math.hypot(*document_vector) == pytest.approx(1.0)


def test_service_rejects_invalid_vector_length():
    service = EmbeddingService(
        FakeProvider(documents=[[1]], query=[1]), settings=settings()
    )
    with pytest.raises(EmbeddingValidationError, match="exactly 2"):
        service.embed_documents(["chunk"])


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, "not-a-number"])
def test_service_rejects_non_finite_or_invalid_values(bad_value):
    service = EmbeddingService(
        FakeProvider(documents=[[bad_value, 1]], query=[bad_value, 1]),
        settings=settings(),
    )
    with pytest.raises(EmbeddingValidationError):
        service.embed_query("question")


def test_service_rejects_zero_vector():
    service = EmbeddingService(FakeProvider(query=[0, 0]), settings=settings())
    with pytest.raises(EmbeddingValidationError, match="non-zero norm"):
        service.embed_query("question")


def test_gemini_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = GeminiEmbeddingProvider(settings(api_key=None))
    with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
        provider.embed_query("question")


def test_api_errors_are_sanitized_and_do_not_expose_api_key():
    secret = "do-not-leak-this-key"
    client = FakeClient(error=RuntimeError(f"request failed with key {secret}"))
    provider = GeminiEmbeddingProvider(settings(api_key=secret), client=client)

    with pytest.raises(EmbeddingProviderError) as error:
        provider.embed_query("question")

    assert secret not in str(error.value)
    assert "request failed with key" not in str(error.value)


def test_embedding_settings_repr_does_not_expose_api_key():
    secret = "do-not-leak-this-key"
    assert secret not in repr(settings(api_key=secret))
