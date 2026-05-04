"""add data_quality_score column

Revision ID: 002
Revises: 001
Create Date: 2026-05-03
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "002"
down_revision: Union[str, None] = "001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "catalog_items",
        sa.Column("data_quality_score", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("catalog_items", "data_quality_score")
