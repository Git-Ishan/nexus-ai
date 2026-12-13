from typing import TYPE_CHECKING

from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.document import Document


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    # Nullable so existing users survive the additive migration. Legacy users
    # need to register a new account or have a password set before login works.
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)

    documents: Mapped[list["Document"]] = relationship(back_populates="owner")
