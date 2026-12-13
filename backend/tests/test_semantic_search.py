from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql

from app.api.chat import build_semantic_search_statement
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_semantic_search_uses_query_embedding_and_returns_chunk_metadata(
    client,
    register_and_login,
    fake_embedding_service,
    fake_generation_service,
    monkeypatch,
):
    _service, fake_models = fake_embedding_service
    _generation, generation_models = fake_generation_service
    user, token = register_and_login("Alice", "search@example.com")
    expected = SimpleNamespace(
        document_id=12,
        filename="guide.pdf",
        page_number=3,
        chunk_index=1,
        content="Relevant passage",
        cosine_distance=0.125,
    )
    generation_models.generation_text = (
        '{"answer":"The policy permits annual leave.","source_ids":["S1"]}'
    )
    captured = {}

    def search(_db, *, owner_id, query_embedding, limit):
        captured.update(
            owner_id=owner_id,
            query_embedding=query_embedding,
            limit=limit,
        )
        return [expected]

    monkeypatch.setattr("app.api.chat.search_document_chunks", search)
    response = client.post(
        "/chat",
        headers=bearer(token),
        json={"question": "Where is the setup guide?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The policy permits annual leave.",
        "citations": [
            {
                "filename": "guide.pdf",
                "document_id": 12,
                "page_number": 3,
                "chunk_index": 1,
            }
        ],
    }
    assert captured["owner_id"] == user["id"]
    assert captured["limit"] == 5
    assert len(captured["query_embedding"]) == 768
    assert fake_models.calls[-1]["contents"] == ["Where is the setup guide?"]
    assert fake_models.calls[-1]["config"].task_type == "RETRIEVAL_QUERY"
    assert fake_models.calls[-1]["config"].output_dimensionality == 768
    assert generation_models.generation_calls[-1]["model"] == "test-generation-model"
    assert "Relevant passage" in generation_models.generation_calls[-1]["contents"]
    assert "guide.pdf" in generation_models.generation_calls[-1]["contents"]
    assert "page_number" in generation_models.generation_calls[-1]["contents"]
    assert '"source_id": "S1"' in generation_models.generation_calls[-1]["contents"]
    config = generation_models.generation_calls[-1]["config"]
    assert "only the supplied document excerpts" in config.system_instruction
    assert config.temperature == 0.0


def test_semantic_search_returns_empty_list_when_nothing_matches(
    client, register_and_login, monkeypatch, fake_generation_service
):
    _, token = register_and_login("Alice", "empty-search@example.com")
    _service, fake_models = fake_generation_service
    monkeypatch.setattr("app.api.chat.search_document_chunks", lambda *a, **kw: [])

    response = client.post(
        "/chat", headers=bearer(token), json={"question": "unknown topic"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The uploaded documents do not provide enough information to answer that question.",
        "citations": [],
    }
    assert fake_models.generation_calls == []


def test_annual_leave_answer_cites_only_supporting_page_and_excludes_irrelevant_pages(
    client, register_and_login, fake_generation_service, monkeypatch
):
    _service, fake_models = fake_generation_service
    _, token = register_and_login("Alice", "annual-citation@example.com")
    fake_models.generation_text = (
        '{"answer":"Annual leave is described in the policy.","source_ids":["S1"]}'
    )
    retrieved = [
        SimpleNamespace(
            document_id=12,
            filename="leave-policy.pdf",
            page_number=1,
            chunk_index=0,
            content="Annual leave allowance details.",
            cosine_distance=0.1,
        ),
        SimpleNamespace(
            document_id=12,
            filename="leave-policy.pdf",
            page_number=2,
            chunk_index=0,
            content="Sick leave policy details.",
            cosine_distance=0.2,
        ),
        SimpleNamespace(
            document_id=12,
            filename="leave-policy.pdf",
            page_number=3,
            chunk_index=0,
            content="Work from home policy details.",
            cosine_distance=0.3,
        ),
    ]
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: retrieved
    )

    response = client.post(
        "/chat",
        headers=bearer(token),
        json={"question": "What does the policy say about annual leave?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Annual leave is described in the policy.",
        "citations": [
            {
                "filename": "leave-policy.pdf",
                "document_id": 12,
                "page_number": 1,
                "chunk_index": 0,
            }
        ],
    }
    prompt = fake_models.generation_calls[-1]["contents"]
    assert '"source_id": "S1"' in prompt
    assert '"source_id": "S2"' in prompt
    assert '"source_id": "S3"' in prompt


def test_mixed_valid_and_unknown_source_ids_only_cite_valid_retrieved_source(
    client, register_and_login, fake_generation_service, monkeypatch
):
    _service, fake_models = fake_generation_service
    _, token = register_and_login("Alice", "mixed-sources@example.com")
    fake_models.generation_text = (
        '{"answer":"The source supports the answer.","source_ids":["S1","S999"]}'
    )
    chunk = SimpleNamespace(
        document_id=14,
        filename="actual-source.pdf",
        page_number=4,
        chunk_index=1,
        content="Verified evidence.",
        cosine_distance=0.2,
    )
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: [chunk]
    )

    response = client.post(
        "/chat", headers=bearer(token), json={"question": "What is supported?"}
    )

    assert response.status_code == 200
    assert response.json()["citations"] == [
        {
            "filename": "actual-source.pdf",
            "document_id": 14,
            "page_number": 4,
            "chunk_index": 1,
        }
    ]


def test_out_of_context_question_returns_insufficient_information(
    client, register_and_login, fake_generation_service, monkeypatch
):
    _service, fake_models = fake_generation_service
    _, token = register_and_login("Alice", "out-of-context@example.com")
    fake_models.generation_text = (
        '{"answer":"The uploaded documents do not provide enough information to '
        'answer that question.","source_ids":[]}'
    )
    chunk = SimpleNamespace(
        document_id=4,
        filename="benefits.pdf",
        page_number=2,
        chunk_index=0,
        content="Sick leave policy information.",
        cosine_distance=0.2,
    )
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: [chunk]
    )

    response = client.post(
        "/chat",
        headers=bearer(token),
        json={"question": "What is the company's office address?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "The uploaded documents do not provide enough information to answer that question."
    )
    assert response.json()["citations"] == []
    assert len(fake_models.generation_calls) == 1


def test_citations_are_built_from_retrieved_rows_not_generated_text(
    client, register_and_login, fake_generation_service, monkeypatch
):
    _service, fake_models = fake_generation_service
    _, token = register_and_login("Alice", "citation-source@example.com")
    fake_models.generation_text = (
        '{"answer":"The source says yes.","source_ids":["S999"],'
        '"filename":"invented.pdf","page_number":999,"document_id":999}'
    )
    chunk = SimpleNamespace(
        document_id=8,
        filename="actual.pdf",
        page_number=6,
        chunk_index=2,
        content="The source passage.",
        cosine_distance=0.1,
    )
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: [chunk]
    )

    response = client.post(
        "/chat", headers=bearer(token), json={"question": "What does it say?"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The uploaded documents do not provide enough information to answer that question.",
        "citations": [],
    }


def test_generation_provider_failure_is_sanitized(
    client, register_and_login, fake_generation_service, monkeypatch
):
    _service, fake_models = fake_generation_service
    _, token = register_and_login("Alice", "generation-error@example.com")
    fake_models.generation_error = RuntimeError("private provider response")
    chunk = SimpleNamespace(
        document_id=3,
        filename="notes.pdf",
        page_number=1,
        chunk_index=0,
        content="Relevant text.",
        cosine_distance=0.3,
    )
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: [chunk]
    )

    response = client.post(
        "/chat", headers=bearer(token), json={"question": "Question?"}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Unable to generate an answer"}
    assert "private provider response" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "question", "limit": 0},
        {"question": "question", "limit": 11},
        {"question": "question", "user_id": 123},
        {"question": "question", "owner_id": 123},
    ],
)
def test_semantic_search_rejects_invalid_question_or_limit(
    client, register_and_login, payload
):
    _, token = register_and_login("Alice", "validation@example.com")

    response = client.post("/chat", headers=bearer(token), json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize("limit", [1, 5, 10])
def test_semantic_search_accepts_bounded_limit(
    client, register_and_login, monkeypatch, limit
):
    _, token = register_and_login("Alice", f"limit{limit}@example.com")
    observed_limits = []
    monkeypatch.setattr(
        "app.api.chat.search_document_chunks",
        lambda _db, **kwargs: observed_limits.append(kwargs["limit"]) or [],
    )

    response = client.post(
        "/chat",
        headers=bearer(token),
        json={"question": "question", "limit": limit},
    )

    assert response.status_code == 200
    assert observed_limits == [limit]


def test_search_statement_enforces_owner_non_null_and_cosine_ordering():
    statement = build_semantic_search_statement(
        owner_id=42,
        query_embedding=[0.0] * 768,
        limit=7,
    )
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled).lower()

    assert "join documents" in sql
    assert "documents.owner_id =" in sql
    assert "document_chunks.embedding is not null" in sql
    assert "document_chunks.embedding <=>" in sql
    assert "order by cosine_distance asc" in sql
    assert "limit" in sql
    assert 42 in compiled.params.values()
    assert 7 in compiled.params.values()


def test_search_statement_returns_selected_document_and_chunk_fields():
    statement = build_semantic_search_statement(
        owner_id=9,
        query_embedding=[0.0] * 768,
        limit=5,
    )
    selected = [column.key for column in statement.selected_columns]

    assert selected == [
        "document_id",
        "filename",
        "page_number",
        "chunk_index",
        "content",
        "cosine_distance",
    ]


def test_search_statement_keeps_existing_models_and_relationships():
    assert DocumentChunk.document.property.back_populates == "chunks"
    assert Document.chunks.property.back_populates == "document"
    assert User.documents.property.back_populates == "owner"
