from fastapi import APIRouter
from app.schemas.chat import ChatRequest

router = APIRouter()

@router.get("/")
def root():
    return {"message": "Welcome to Nexus AI"}

@router.post("/test")
def test_post():
    return {"message": "POST request received"}

@router.get("/documents/{document_id}")
def get_document(document_id : int):
    return {"document_id": document_id}

@router.get("/documents")
def list_documents(status: str):
    return {"status" : status}

@router.post("/chat")
def chat(request : ChatRequest):
    return {"received message" : request.message, 
            "user ID" : request.user_id
            }
