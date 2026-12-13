import os
from types import SimpleNamespace

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "sqlite://")
if not TEST_DATABASE_URL.startswith("sqlite:"):
    raise RuntimeError(
        "TEST_DATABASE_URL must use SQLite; tests must not use PostgreSQL"
    )

# Do not inherit DATABASE_URL from a developer's shell or .env into the app's
# module-level engine. The API tests use their own in-memory SQLite engine too.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["JWT_SECRET_KEY"] = "test-only-secret-key-with-at-least-32-bytes"

import pytest
from fastapi.testclient import TestClient
from google.genai import types
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.models import Document, User  # noqa: F401
from app.services.embedding_service import (
    EmbeddingService,
    EmbeddingSettings,
    GeminiEmbeddingProvider,
)
from app.services.generation_service import (
    GeminiGenerationProvider,
    GenerationService,
    GenerationSettings,
)


class FakeGeminiModels:
    def __init__(self):
        self.calls = []
        self.vectors = None
        self.error = None
        self.generation_calls = []
        self.generation_text = (
            '{"answer":"A grounded test answer.","source_ids":["S1"]}'
        )
        self.generation_error = None

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error

        vectors = self.vectors
        if vectors is None:
            vectors = []
            for index, _text in enumerate(kwargs["contents"]):
                vector = [0.0] * 768
                vector[index % 768] = 1.0
                vectors.append(vector)
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=vector) for vector in vectors]
        )

    def generate_content(self, **kwargs):
        self.generation_calls.append(kwargs)
        if self.generation_error is not None:
            raise self.generation_error
        return SimpleNamespace(text=self.generation_text)


@pytest.fixture(autouse=True)
def fake_embedding_service(monkeypatch):
    fake_models = FakeGeminiModels()
    settings = EmbeddingSettings(dimensions=768, api_key=None)
    provider = GeminiEmbeddingProvider(
        settings=settings,
        client=SimpleNamespace(models=fake_models),
    )
    service = EmbeddingService(provider=provider, settings=settings)
    monkeypatch.setattr("app.api.documents.embedding_service", service)
    monkeypatch.setattr("app.api.chat.embedding_service", service)
    return service, fake_models


@pytest.fixture
def fake_generation_service(monkeypatch, fake_embedding_service):
    _embedding, fake_models = fake_embedding_service
    settings = GenerationSettings(model="test-generation-model", api_key=None)
    provider = GeminiGenerationProvider(
        settings=settings,
        client=SimpleNamespace(models=fake_models),
    )
    service = GenerationService(provider=provider, settings=settings)
    monkeypatch.setattr("app.api.chat.generation_service", service)
    return service, fake_models


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.state.test_session_factory = TestingSessionLocal
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def register_and_login(client):
    def make_user(name, email, password="ValidPassword123"):
        response = client.post(
            "/auth/register",
            json={"name": name, "email": email, "password": password},
        )
        assert response.status_code == 201, response.text
        token_response = client.post(
            "/auth/token", data={"username": email, "password": password}
        )
        assert token_response.status_code == 200, token_response.text
        return response.json(), token_response.json()["access_token"]

    return make_user
