import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.auth import get_current_user
from app.database.session import get_db
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.schemas.document import DocumentChunkResponse, DocumentResponse
from app.services.chunking_service import chunk_text
from app.services.embedding_service import EmbeddingService, EmbeddingValidationError
from app.services.pdf_service import extract_text_from_pdf

router = APIRouter()
logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
embedding_service = EmbeddingService()


async def _close_upload(file: UploadFile) -> None:
    try:
        await file.close()
    except Exception:
        logger.exception("Failed to close uploaded PDF stream")


def _cleanup_new_upload(file_path: Path, file_created: bool) -> None:
    if not file_created:
        return
    try:
        file_path.unlink(missing_ok=True)
    except OSError:
        logger.exception(
            "Failed to remove uploaded PDF after ingestion failure: %s", file_path
        )


def _rollback_ingestion(db: Session) -> None:
    try:
        db.rollback()
    except Exception:
        logger.exception("Failed to roll back PDF ingestion transaction")


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.owner_id == current_user.id)
        .first()
    )

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return document


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(
    db: Session = Depends(get_db), current_user: User = Depends(get_current_user)
):
    documents = db.query(Document).filter(Document.owner_id == current_user.id).all()

    return documents


@router.get(
    "/documents/{document_id}/chunks",
    response_model=list[DocumentChunkResponse],
)
def list_document_chunks(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = (
        db.query(Document.id)
        .filter(Document.id == document_id, Document.owner_id == current_user.id)
        .first()
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.page_number, DocumentChunk.chunk_index)
        .all()
    )
    return [
        {
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.content,
        }
        for chunk in chunks
    ]


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.owner_id == current_user.id)
        .first()
    )

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    file_path = Path(document.file_path)

    db.delete(document)
    db.commit()

    try:
        upload_root = UPLOAD_DIR.resolve()
        resolved_file_path = file_path.resolve()
        if resolved_file_path.is_relative_to(upload_root):
            resolved_file_path.unlink(missing_ok=True)
    except OSError:
        # Database record is deleted, but physical file cleanup failed.
        pass


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        await _close_upload(file)
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_id = uuid.uuid4()
    stored_filename = f"{file_id}.pdf"
    file_path = UPLOAD_DIR / stored_filename
    filename = file.filename
    owner_id = current_user.id

    try:
        content = await file.read(15 * 1024 * 1024 + 1)
    except asyncio.CancelledError:
        _rollback_ingestion(db)
        await _close_upload(file)
        raise
    except Exception as exc:
        _rollback_ingestion(db)
        await _close_upload(file)
        raise HTTPException(status_code=500, detail="PDF ingestion failed") from exc

    if len(content) > 15 * 1024 * 1024:
        await _close_upload(file)
        raise HTTPException(status_code=413, detail="PDF file exceeds 15 MB")

    if not content.startswith(b"%PDF-"):
        await _close_upload(file)
        raise HTTPException(status_code=400, detail="Invalid PDF file")

    file_created = False
    try:
        with file_path.open("xb") as stored_file:
            file_created = True
            stored_file.write(content)

        try:
            pages = extract_text_from_pdf(str(file_path))
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="Unable to extract text from PDF"
            ) from exc

        chunks = chunk_text(pages)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="PDF contains no extractable text",
            )

        embedding_dimensions = DocumentChunk.__table__.c.embedding.type.dim
        if embedding_service.settings.dimensions != embedding_dimensions:
            raise EmbeddingValidationError(
                "Configured embedding dimensions do not match chunk storage"
            )
        chunk_embeddings = await run_in_threadpool(
            embedding_service.embed_documents,
            [chunk["text"] for chunk in chunks],
        )

        new_document = Document(
            filename=filename,
            file_path=str(file_path),
            owner_id=owner_id,
        )
        db.add(new_document)
        db.flush()
        db.add_all(
            [
                DocumentChunk(
                    document_id=new_document.id,
                    page_number=chunk["page_number"],
                    chunk_index=chunk["chunk_index"],
                    content=chunk["text"],
                    embedding=embedding,
                )
                for chunk, embedding in zip(chunks, chunk_embeddings, strict=True)
            ]
        )
        document_id = new_document.id
        db.commit()

    except asyncio.CancelledError:
        _rollback_ingestion(db)
        _cleanup_new_upload(file_path, file_created)
        raise
    except HTTPException:
        _rollback_ingestion(db)
        _cleanup_new_upload(file_path, file_created)
        raise
    except SQLAlchemyError:
        _rollback_ingestion(db)
        _cleanup_new_upload(file_path, file_created)
        raise HTTPException(
            status_code=500, detail="Failed to save document and extracted chunks"
        )
    except OSError as exc:
        _rollback_ingestion(db)
        _cleanup_new_upload(file_path, file_created)
        raise HTTPException(
            status_code=500, detail="Failed to store or process uploaded PDF"
        ) from exc
    except Exception as exc:
        _rollback_ingestion(db)
        _cleanup_new_upload(file_path, file_created)
        raise HTTPException(status_code=500, detail="PDF ingestion failed") from exc
    finally:
        await _close_upload(file)

    return {
        "message": "PDF uploaded successfully",
        "document_id": document_id,
        "filename": filename,
        "owner_id": owner_id,
    }
