import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, Index, String, Text, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base

IMAGE_EMBEDDING_DIM = 512
TEXT_EMBEDDING_DIM = 384


class CatalogItem(Base):
    __tablename__ = "catalog_items"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    brand: Mapped[str] = mapped_column(String(255), index=True)
    product_name: Mapped[str] = mapped_column(String(512))
    season: Mapped[str | None] = mapped_column(String(64))
    category: Mapped[str | None] = mapped_column(String(128))
    detail_description: Mapped[str | None] = mapped_column(Text)
    image_url: Mapped[str | None] = mapped_column(Text)
    image_path: Mapped[str | None] = mapped_column(Text)
    image_embedding = mapped_column(Vector(IMAGE_EMBEDDING_DIM), nullable=True)
    text_embedding = mapped_column(Vector(TEXT_EMBEDDING_DIM), nullable=True)
    source: Mapped[str] = mapped_column(String(64), default="manual")
    data_quality_score: Mapped[float | None] = mapped_column(Float, default=None)
    product_group_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), index=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    __table_args__ = (
        Index(
            "ix_catalog_image_embedding",
            "image_embedding",
            postgresql_using="ivfflat",
            postgresql_with={"lists": 100},
            postgresql_ops={"image_embedding": "vector_cosine_ops"},
        ),
    )

    def __repr__(self) -> str:
        return f"<CatalogItem {self.brand} - {self.product_name}>"
