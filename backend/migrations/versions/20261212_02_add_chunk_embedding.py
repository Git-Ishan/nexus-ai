"""Add nullable vector storage to document chunks.

Revision ID: 20261212_02
Revises: 20261212_01
Create Date: 2026-12-12
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision: str = "20261212_02"
down_revision: str | None = "20261212_01"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "document_chunks",
        sa.Column("embedding", VECTOR(768), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("document_chunks", "embedding")
