from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    user_id: int

class ChatResponse(BaseModel):
    received_message: str
    user_id: int    