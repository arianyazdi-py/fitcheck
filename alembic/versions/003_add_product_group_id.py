"""add product_group_id column

Revision ID: 003
Revises: 002
Create Date: 2026-05-04
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision: str = "003"
down_revision: Union[str, None] = "002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "catalog_items",
        sa.Column("product_group_id", UUID(as_uuid=True), nullable=True),
    )
    op.create_index(
        "ix_catalog_items_product_group_id",
        "catalog_items",
        ["product_group_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_catalog_items_product_group_id", table_name="catalog_items")
    op.drop_column("catalog_items", "product_group_id")
