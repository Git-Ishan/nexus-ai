import importlib

from pgvector.sqlalchemy import VECTOR

from app.models.document import Document
from app.models.document_chunk import DocumentChunk


def test_document_chunk_embedding_is_nullable_vector_768():
    column = DocumentChunk.__table__.c.embedding

    assert isinstance(column.type, VECTOR)
    assert column.type.dim == 768
    assert column.nullable is True
    assert column.server_default is None


def test_document_chunk_existing_columns_and_relationships_are_preserved():
    assert set(DocumentChunk.__table__.columns.keys()) == {
        "id",
        "document_id",
        "page_number",
        "chunk_index",
        "content",
        "created_at",
        "embedding",
    }
    assert Document.chunks.property.back_populates == "document"
    assert DocumentChunk.document.property.back_populates == "chunks"

    document = Document(filename="existing.pdf", file_path="existing.pdf", owner_id=1)
    chunk = DocumentChunk(page_number=1, chunk_index=0, content="existing text")
    document.chunks.append(chunk)

    assert chunk.document is document
    assert chunk.content == "existing text"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0


def test_embedding_migration_is_additive_and_reversible(monkeypatch):
    migration = importlib.import_module(
        "migrations.versions.20261212_02_add_chunk_embedding"
    )

    class OperationRecorder:
        def __init__(self):
            self.calls = []

        def execute(self, statement):
            self.calls.append(("execute", statement))

        def add_column(self, table_name, column):
            self.calls.append(("add_column", table_name, column))

        def drop_column(self, table_name, column_name):
            self.calls.append(("drop_column", table_name, column_name))

    recorder = OperationRecorder()
    monkeypatch.setattr(migration, "op", recorder)

    assert migration.revision == "20261212_02"
    assert migration.down_revision == "20261212_01"

    migration.upgrade()
    assert recorder.calls[0] == (
        "execute",
        "CREATE EXTENSION IF NOT EXISTS vector",
    )
    operation, table_name, column = recorder.calls[1]
    assert operation == "add_column"
    assert table_name == "document_chunks"
    assert column.name == "embedding"
    assert isinstance(column.type, VECTOR)
    assert column.type.dim == 768
    assert column.nullable is True
    assert column.server_default is None
    assert len(recorder.calls) == 2

    recorder.calls.clear()
    migration.downgrade()
    assert recorder.calls == [("drop_column", "document_chunks", "embedding")]
