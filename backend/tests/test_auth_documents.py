from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pymupdf
import pytest
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.api.documents import UPLOAD_DIR
from app.core.security import verify_password
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.services.chunking_service import chunk_text as split_text


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def make_pdf(page_texts):
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_registration_hashes_password_and_login_succeeds(client):
    response = client.post(
        "/auth/register",
        json={
            "name": "Alice",
            "email": "Alice@example.com",
            "password": "ValidPassword123",
        },
    )
    assert response.status_code == 201
    assert "password_hash" not in response.json()

    db = client.app.state.test_session_factory()
    try:
        user = db.query(User).one()
        assert user.email == "alice@example.com"
        assert user.password_hash != "ValidPassword123"
        assert verify_password("ValidPassword123", user.password_hash)
    finally:
        db.close()

    token = client.post(
        "/auth/token",
        data={"username": "alice@example.com", "password": "ValidPassword123"},
    )
    assert token.status_code == 200
    assert token.json()["token_type"] == "bearer"


def test_password_with_surrounding_spaces_is_preserved(client):
    password = "  ValidPassword123  "
    registered = client.post(
        "/auth/register",
        json={"name": "Alice", "email": "alice@example.com", "password": password},
    )
    assert registered.status_code == 201

    login = client.post(
        "/auth/token",
        data={"username": "alice@example.com", "password": password},
    )
    assert login.status_code == 200

    db = client.app.state.test_session_factory()
    try:
        user = db.query(User).one()
        assert verify_password(password, user.password_hash)
        assert not verify_password(password.strip(), user.password_hash)
    finally:
        db.close()


def test_registration_validates_inputs_and_rejects_duplicate_email(client):
    payload = {
        "name": "Alice",
        "email": "alice@example.com",
        "password": "ValidPassword123",
    }
    assert client.post("/auth/register", json=payload).status_code == 201
    assert client.post("/auth/register", json=payload).status_code == 409
    assert (
        client.post(
            "/auth/register",
            json={**payload, "email": "not-an-email"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/auth/register",
            json={**payload, "password": "short"},
        ).status_code
        == 422
    )


def test_login_rejects_invalid_credentials(client, register_and_login):
    register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/auth/token",
        data={"username": "alice@example.com", "password": "WrongPassword123"},
    )
    assert response.status_code == 401


def test_documents_require_valid_token(client):
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers=bearer("not-a-jwt")).status_code == 401


def test_expired_jwt_is_rejected(client):
    expired_token = jwt.encode(
        {
            "sub": "1",
            "iat": datetime.now(UTC) - timedelta(minutes=2),
            "exp": datetime.now(UTC) - timedelta(minutes=1),
        },
        "test-only-secret-key-with-at-least-32-bytes",
        algorithm="HS256",
    )
    assert client.get("/documents", headers=bearer(expired_token)).status_code == 401


def test_chat_rejects_forged_user_id(client, register_and_login, monkeypatch):
    user, token = register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/chat",
        headers=bearer(token),
        json={"message": "hello", "user_id": user["id"] + 1},
    )
    assert response.status_code == 422

    monkeypatch.setattr(
        "app.api.chat.search_document_chunks", lambda *args, **kwargs: []
    )
    accepted = client.post("/chat", headers=bearer(token), json={"question": "hello"})
    assert accepted.status_code == 200
    assert accepted.json() == {
        "answer": "The uploaded documents do not provide enough information to answer that question.",
        "citations": [],
    }


def test_upload_directory_is_anchored_to_backend():
    backend_root = Path(__file__).resolve().parents[1]
    assert UPLOAD_DIR == backend_root / "uploads"
    assert UPLOAD_DIR.is_absolute()


def test_document_ownership_and_client_cannot_set_owner_or_path(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    alice, alice_token = register_and_login("Alice", "alice@example.com")
    _bob, bob_token = register_and_login("Bob", "bob@example.com")

    uploaded = client.post(
        "/upload",
        headers=bearer(alice_token),
        files={
            "file": (
                "alice.pdf",
                make_pdf(["Alice private document"]),
                "application/pdf",
            )
        },
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document_id"]
    assert uploaded.json()["owner_id"] == alice["id"]

    assert len(client.get("/documents", headers=bearer(alice_token)).json()) == 1
    assert client.get("/documents", headers=bearer(bob_token)).json() == []
    assert (
        client.get(f"/documents/{document_id}", headers=bearer(bob_token)).status_code
        == 404
    )
    assert (
        client.delete(
            f"/documents/{document_id}", headers=bearer(bob_token)
        ).status_code
        == 404
    )
    db = client.app.state.test_session_factory()
    try:
        stored_document = db.query(Document).filter(Document.id == document_id).one()
        alice_file = Path(stored_document.file_path)
        assert alice_file.is_file()
    finally:
        db.close()
    assert alice_file.is_file()
    assert (
        client.get(f"/documents/{document_id}", headers=bearer(alice_token)).status_code
        == 200
    )
    assert (
        client.get(
            f"/documents/{document_id}/chunks", headers=bearer(bob_token)
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/documents/{document_id}/chunks", headers=bearer(alice_token)
        ).json()[0]["text"]
        == "Alice private document"
    )

    # PDF upload is the only document-creation path; metadata-only creation is gone.
    assert (
        client.post(
            "/documents", headers=bearer(bob_token), json={"filename": "forged.pdf"}
        ).status_code
        == 405
    )

    assert (
        client.delete(
            f"/documents/{document_id}", headers=bearer(alice_token)
        ).status_code
        == 204
    )
    assert list(tmp_path.iterdir()) == []


def test_upload_extracts_and_persists_page_aware_chunks(
    client, register_and_login, tmp_path, monkeypatch, fake_embedding_service
):
    _service, fake_models = fake_embedding_service
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    user, token = register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={
            "file": (
                "pages.pdf",
                make_pdf(["First page alpha", "Second page beta"]),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 201, response.text
    document_id = response.json()["document_id"]
    assert len(fake_models.calls) == 1
    assert fake_models.calls[0]["contents"] == [
        "First page alpha",
        "Second page beta",
    ]
    assert fake_models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert fake_models.calls[0]["config"].output_dimensionality == 768

    db = client.app.state.test_session_factory()
    try:
        document = db.query(Document).filter(Document.id == document_id).one()
        chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.page_number, DocumentChunk.chunk_index)
            .all()
        )
        assert document.owner_id == user["id"]
        assert [chunk.page_number for chunk in chunks] == [1, 2]
        assert [chunk.chunk_index for chunk in chunks] == [0, 0]
        assert [chunk.content for chunk in chunks] == [
            "First page alpha",
            "Second page beta",
        ]
        assert len(chunks[0].embedding) == 768
        assert len(chunks[1].embedding) == 768
        assert chunks[0].embedding[0] == 1.0
        assert chunks[1].embedding[1] == 1.0
        assert all(chunk.created_at is not None for chunk in chunks)
    finally:
        db.close()

    # Listing existing data does not send its chunks back through embedding.
    assert client.get("/documents", headers=bearer(token)).status_code == 200
    assert len(fake_models.calls) == 1

    response_chunks = client.get(
        f"/documents/{document_id}/chunks", headers=bearer(token)
    )
    assert response_chunks.status_code == 200
    assert response_chunks.json() == [
        {"page_number": 1, "chunk_index": 0, "text": "First page alpha"},
        {"page_number": 2, "chunk_index": 0, "text": "Second page beta"},
    ]


def test_single_page_chunks_increment_indexes(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)

    def small_chunks(pages):
        return split_text(pages, chunk_size=3, overlap=1)

    monkeypatch.setattr("app.api.documents.chunk_text", small_chunks)
    _, token = register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={
            "file": (
                "multi-chunk.pdf",
                make_pdf(["one two three four five six seven"]),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 201, response.text

    chunks = client.get(
        f"/documents/{response.json()['document_id']}/chunks",
        headers=bearer(token),
    ).json()
    assert [chunk["page_number"] for chunk in chunks] == [1, 1, 1]
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]


def test_embedding_failure_rolls_back_and_removes_new_upload(
    client, register_and_login, tmp_path, monkeypatch, fake_embedding_service
):
    _, fake_models = fake_embedding_service
    fake_models.error = RuntimeError("simulated provider failure")
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", "alice@example.com")

    response = client.post(
        "/upload",
        headers=bearer(token),
        files={
            "file": (
                "embedding-failure.pdf",
                make_pdf(["fresh text"]),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "PDF ingestion failed"
    assert len(fake_models.calls) == 1

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("invalid_kind", ["wrong_length", "non_finite"])
def test_invalid_embeddings_roll_back_and_remove_new_upload(
    invalid_kind,
    client,
    register_and_login,
    tmp_path,
    monkeypatch,
    fake_embedding_service,
):
    _, fake_models = fake_embedding_service
    if invalid_kind == "wrong_length":
        fake_models.vectors = [[1.0] * 767]
    else:
        fake_models.vectors = [[float("nan")] + [0.0] * 767]

    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", f"{invalid_kind}@example.com")
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={
            "file": (
                "invalid-embedding.pdf",
                make_pdf(["fresh text"]),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "PDF ingestion failed"
    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()
    assert list(tmp_path.iterdir()) == []


def test_textless_pdf_is_rejected_without_records_or_files(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={"file": ("blank.pdf", make_pdf([""]), "application/pdf")},
    )
    assert response.status_code == 422

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()
    assert list(tmp_path.iterdir()) == []


def test_malformed_pdf_is_rejected_and_removed(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", "alice@example.com")
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={"file": ("broken.pdf", b"%PDF-1.7\\nnot a real PDF", "application/pdf")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unable to extract text from PDF"
    assert list(tmp_path.iterdir()) == []

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()


def test_upload_closes_stream_when_initial_read_fails(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", "read-failure@example.com")
    original_read = StarletteUploadFile.read
    original_close = StarletteUploadFile.close
    closed_uploads = []

    async def fail_initial_read(upload, size=-1):
        if upload.filename == "read-failure.pdf":
            raise RuntimeError("simulated upload stream read failure")
        return await original_read(upload, size)

    async def record_close(upload):
        if upload.filename == "read-failure.pdf":
            closed_uploads.append(upload.filename)
        await original_close(upload)

    monkeypatch.setattr(StarletteUploadFile, "read", fail_initial_read)
    monkeypatch.setattr(StarletteUploadFile, "close", record_close)

    response = client.post(
        "/upload",
        headers=bearer(token),
        files={"file": ("read-failure.pdf", make_pdf(["text"]), "application/pdf")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "PDF ingestion failed"
    assert closed_uploads
    assert list(tmp_path.iterdir()) == []

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()


def test_partial_chunk_flush_failure_rolls_back_and_preserves_unrelated_file(
    client, register_and_login, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    unrelated_file = tmp_path / "keep.txt"
    unrelated_file.write_text("unrelated", encoding="utf-8")
    _, token = register_and_login("Alice", "alice@example.com")

    def small_chunks(pages):
        return split_text(pages, chunk_size=3, overlap=1)

    monkeypatch.setattr("app.api.documents.chunk_text", small_chunks)

    def fail_after_chunk_flush(session, _flush_context):
        if any(isinstance(item, DocumentChunk) for item in session.new):
            raise SQLAlchemyError("simulated failure after first chunk flush")

    event.listen(Session, "after_flush", fail_after_chunk_flush)
    try:
        response = client.post(
            "/upload",
            headers=bearer(token),
            files={
                "file": (
                    "failure.pdf",
                    make_pdf(["one two three four five six seven"]),
                    "application/pdf",
                )
            },
        )
    finally:
        event.remove(Session, "after_flush", fail_after_chunk_flush)
    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save document and extracted chunks"

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()
    assert unrelated_file.read_text(encoding="utf-8") == "unrelated"
    assert list(tmp_path.iterdir()) == [unrelated_file]


def test_cleanup_and_close_failures_are_logged_without_masking_processing_error(
    client, register_and_login, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", tmp_path)
    _, token = register_and_login("Alice", "alice@example.com")

    def fail_chunking(_pages):
        raise ValueError("original chunking failure")

    monkeypatch.setattr("app.api.documents.chunk_text", fail_chunking)
    original_unlink = Path.unlink

    def fail_upload_unlink(path, *args, **kwargs):
        if path.parent == tmp_path:
            raise OSError("simulated unlink failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_upload_unlink)
    original_close = StarletteUploadFile.close
    failed_close_ids = set()

    async def fail_close_once(upload):
        if upload.filename == "cleanup.pdf" and id(upload) not in failed_close_ids:
            failed_close_ids.add(id(upload))
            raise OSError("simulated close failure")
        await original_close(upload)

    monkeypatch.setattr(StarletteUploadFile, "close", fail_close_once)
    response = client.post(
        "/upload",
        headers=bearer(token),
        files={"file": ("cleanup.pdf", make_pdf(["one two three"]), "application/pdf")},
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "PDF ingestion failed"
    assert "original chunking failure" in caplog.text
    assert "simulated unlink failure" in caplog.text
    assert "simulated close failure" in caplog.text
    assert len(list(tmp_path.glob("*.pdf"))) == 1

    db = client.app.state.test_session_factory()
    try:
        assert db.query(Document).count() == 0
        assert db.query(DocumentChunk).count() == 0
    finally:
        db.close()


def test_delete_does_not_follow_traversal_path_outside_upload_directory(
    client, register_and_login, tmp_path, monkeypatch
):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = tmp_path / "important.txt"
    outside_file.write_text("keep", encoding="utf-8")
    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", upload_dir)
    user, token = register_and_login("Alice", "alice@example.com")
    db = client.app.state.test_session_factory()
    try:
        document = Document(
            filename="traversal.pdf",
            file_path=str(upload_dir / ".." / outside_file.name),
            owner_id=user["id"],
        )
        db.add(document)
        db.commit()
        document_id = document.id
    finally:
        db.close()

    response = client.delete(f"/documents/{document_id}", headers=bearer(token))
    assert response.status_code == 204
    assert outside_file.read_text(encoding="utf-8") == "keep"


def test_delete_does_not_follow_symlink_outside_upload_directory(
    client, register_and_login, tmp_path, monkeypatch
):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = tmp_path / "important.txt"
    outside_file.write_text("keep", encoding="utf-8")
    symlink = upload_dir / "linked.pdf"
    try:
        symlink.symlink_to(outside_file)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    monkeypatch.setattr("app.api.documents.UPLOAD_DIR", upload_dir)
    user, token = register_and_login("Alice", "alice@example.com")
    db = client.app.state.test_session_factory()
    try:
        document = Document(
            filename="symlink.pdf", file_path=str(symlink), owner_id=user["id"]
        )
        db.add(document)
        db.commit()
        document_id = document.id
    finally:
        db.close()

    response = client.delete(f"/documents/{document_id}", headers=bearer(token))
    assert response.status_code == 204
    assert outside_file.read_text(encoding="utf-8") == "keep"
    assert symlink.is_symlink()


def test_token_for_nonexistent_user_is_rejected(client, register_and_login):
    _, token = register_and_login("Alice", "alice@example.com")
    # The token subject is looked up on every request, so deleted accounts stop working.
    db = client.app.state.test_session_factory()
    try:
        user = db.query(User).one()
        db.delete(user)
        db.commit()
    finally:
        db.close()
    assert client.get("/documents", headers=bearer(token)).status_code == 401
