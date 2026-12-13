from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be empty")
        return question


class Citation(BaseModel):
    filename: str
    document_id: int
    page_number: int
    chunk_index: int


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
