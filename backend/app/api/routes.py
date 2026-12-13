from fastapi import APIRouter

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.documents import router as document_router

router = APIRouter()

router.include_router(auth_router)
router.include_router(document_router)
router.include_router(chat_router)


@router.get("/")
def root():
    return {"message": "Welcome to Nexus AI"}


@router.post("/test")
def test_post():
    return {"message": "POST request received"}
