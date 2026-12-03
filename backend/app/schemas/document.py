from pydantic import BaseModel


class DocumentCreate(BaseModel):
    filename: str
    file_path: str
    owner_id: int


class DocumentResponse(BaseModel):
    id: int
    filename: str
    file_path: str
    owner_id: int
