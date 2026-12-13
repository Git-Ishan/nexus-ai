from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth import get_current_user
from app.database.session import get_db
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.generation_service import (
    DEFAULT_INSUFFICIENT_ANSWER,
    GenerationError,
    GenerationService,
    RetrievedContext,
)

router = APIRouter()
embedding_service = EmbeddingService()
generation_service = GenerationService()


def build_semantic_search_statement(
    *, owner_id: int, query_embedding: list[float], limit: int
):
    cosine_distance = DocumentChunk.embedding.cosine_distance(query_embedding).label(
        "cosine_distance"
    )
    return (
        select(
            Document.id.label("document_id"),
            Document.filename.label("filename"),
            DocumentChunk.page_number.label("page_number"),
            DocumentChunk.chunk_index.label("chunk_index"),
            DocumentChunk.content.label("content"),
            cosine_distance,
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            Document.owner_id == owner_id,
            DocumentChunk.embedding.is_not(None),
        )
        .order_by(cosine_distance.asc())
        .limit(limit)
    )


def search_document_chunks(
    db: Session, *, owner_id: int, query_embedding: list[float], limit: int
):
    statement = build_semantic_search_statement(
        owner_id=owner_id,
        query_embedding=query_embedding,
        limit=limit,
    )
    return db.execute(statement).all()


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        query_embedding = embedding_service.embed_query(request.question)
    except EmbeddingError:
        raise HTTPException(
            status_code=503, detail="Unable to generate search query embedding"
        ) from None

    rows = search_document_chunks(
        db,
        owner_id=current_user.id,
        query_embedding=query_embedding,
        limit=request.limit,
    )
    if not rows:
        return {"answer": DEFAULT_INSUFFICIENT_ANSWER, "citations": []}

    contexts = [
        RetrievedContext(
            source_id=f"S{index}",
            document_id=row.document_id,
            filename=row.filename,
            page_number=row.page_number,
            chunk_index=row.chunk_index,
            content=row.content,
        )
        for index, row in enumerate(rows, start=1)
    ]
    try:
        generated = generation_service.generate_answer(request.question, contexts)
    except GenerationError:
        raise HTTPException(
            status_code=503, detail="Unable to generate an answer"
        ) from None

    contexts_by_source_id = {context.source_id: context for context in contexts}
    citations = [
        {
            "filename": contexts_by_source_id[source_id].filename,
            "document_id": contexts_by_source_id[source_id].document_id,
            "page_number": contexts_by_source_id[source_id].page_number,
            "chunk_index": contexts_by_source_id[source_id].chunk_index,
        }
        for source_id in generated.source_ids
        if source_id in contexts_by_source_id
    ]
    return {
        "answer": generated.answer,
        "citations": citations,
    }
