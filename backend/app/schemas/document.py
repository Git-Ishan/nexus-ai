from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: int
    filename: str
    owner_id: int


class DocumentChunkResponse(BaseModel):
    page_number: int
    chunk_index: int
    text: str
