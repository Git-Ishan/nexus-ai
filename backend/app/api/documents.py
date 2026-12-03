from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.document import Document
from app.schemas.document import DocumentCreate, DocumentResponse

router = APIRouter()


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(document_id: int, db: Session = Depends(get_db)):
    document = db.query(Document).filter(Document.id == document_id).first()

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return document


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(owner_id: int, db: Session = Depends(get_db)):
    documents = db.query(Document).filter(Document.owner_id == owner_id).all()

    return documents


@router.post("/documents", response_model=DocumentResponse, status_code=201)
def create_document(document_data: DocumentCreate, db: Session = Depends(get_db)):
    new_document = Document(
        filename=document_data.filename,
        file_path=document_data.file_path,
        owner_id=document_data.owner_id,
    )

    db.add(new_document)
    db.commit()
    db.refresh(new_document)

    return new_document


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document = db.query(Document).filter(Document.id == document_id).first()

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    db.delete(document)
    db.commit()
