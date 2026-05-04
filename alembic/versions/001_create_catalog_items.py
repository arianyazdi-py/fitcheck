"""create catalog_items table

Revision ID: 001
Revises:
Create Date: 2026-05-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "catalog_items",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("brand", sa.String(255), nullable=False, index=True),
        sa.Column("product_name", sa.String(512), nullable=False),
        sa.Column("season", sa.String(64), nullable=True),
        sa.Column("category", sa.String(128), nullable=True),
        sa.Column("detail_description", sa.Text(), nullable=True),
        sa.Column("image_url", sa.Text(), nullable=True),
        sa.Column("image_path", sa.Text(), nullable=True),
        sa.Column("image_embedding", Vector(512), nullable=True),
        sa.Column("text_embedding", Vector(384), nullable=True),
        sa.Column("source", sa.String(64), nullable=False, server_default="manual"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )

    op.create_index(
        "ix_catalog_image_embedding",
        "catalog_items",
        ["image_embedding"],
        postgresql_using="ivfflat",
        postgresql_with={"lists": 100},
        postgresql_ops={"image_embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_catalog_image_embedding", table_name="catalog_items")
    op.drop_table("catalog_items")
