from fastapi import APIRouter, HTTPException

router = APIRouter()

@router.get("/documents/{document_id}")
def get_document(document_id : int):
    if document_id == 12:
        return {"document_id": document_id}
    else:
        raise HTTPException (
            status_code = 404, 
            detail = "Document not found"
    )

@router.get("/documents")
def list_documents(status: str):
    return {"status" : status}
