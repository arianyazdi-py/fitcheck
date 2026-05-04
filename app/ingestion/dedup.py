"""
Catalog deduplication — groups similar items by product_group_id.

Two-pass strategy:
1. Name-based: normalize brand+product_name, group exact matches.
2. Visual similarity: within the same brand, cluster ungrouped items
   by cosine similarity on image_embedding above a threshold.

Usage:
    python -m app.ingestion.dedup [--threshold 0.92] [--dry-run]
"""

import argparse
import asyncio
import logging
import os
import re
import sys
import uuid
from collections import defaultdict

import numpy as np
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://fitcheck:fitcheck@localhost:5432/fitcheck",
)


def _normalize_name(brand: str, product_name: str) -> str:
    """Normalize brand + product_name for grouping comparison."""
    combined = f"{brand} {product_name}".lower()
    combined = re.sub(r"[^a-z0-9\s]", "", combined)
    combined = re.sub(r"\s+", " ", combined).strip()
    return combined


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


async def run_dedup(threshold: float = 0.92, dry_run: bool = False):
    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        result = await session.execute(
            text(
                "SELECT id, brand, product_name, image_embedding, product_group_id "
                "FROM catalog_items WHERE image_embedding IS NOT NULL"
            )
        )
        rows = result.fetchall()
        logger.info("Loaded %d catalog items for deduplication", len(rows))

        items = []
        for row_id, brand, product_name, embedding, existing_group in rows:
            emb = None
            if embedding is not None:
                if isinstance(embedding, str):
                    emb = np.array(
                        [float(x) for x in embedding.strip("[]").split(",")],
                        dtype=np.float32,
                    )
                else:
                    emb = np.array(list(embedding), dtype=np.float32)
            items.append({
                "id": row_id,
                "brand": brand,
                "product_name": product_name,
                "embedding": emb,
                "normalized": _normalize_name(brand, product_name),
                "group_id": existing_group,
            })

        # Pass 1: Name-based grouping
        name_groups: dict[str, list[int]] = defaultdict(list)
        for idx, item in enumerate(items):
            name_groups[item["normalized"]].append(idx)

        groups_assigned = 0
        items_grouped = 0
        updates: list[tuple] = []  # (item_id, group_id)

        for normalized, indices in name_groups.items():
            if len(indices) < 2:
                continue

            gid = uuid.uuid4()
            for idx in indices:
                items[idx]["group_id"] = gid
                updates.append((items[idx]["id"], gid))
            groups_assigned += 1
            items_grouped += len(indices)

        logger.info(
            "Pass 1 (name-based): %d groups created, %d items grouped",
            groups_assigned, items_grouped,
        )

        # Pass 2: Visual similarity within same brand for ungrouped items
        ungrouped_by_brand: dict[str, list[int]] = defaultdict(list)
        for idx, item in enumerate(items):
            if item["group_id"] is None and item["embedding"] is not None:
                ungrouped_by_brand[item["brand"]].append(idx)

        visual_groups = 0
        visual_items = 0

        for brand, indices in ungrouped_by_brand.items():
            if len(indices) < 2:
                continue

            assigned = [False] * len(indices)

            for i in range(len(indices)):
                if assigned[i]:
                    continue

                cluster = [i]
                assigned[i] = True
                emb_i = items[indices[i]]["embedding"]

                for j in range(i + 1, len(indices)):
                    if assigned[j]:
                        continue
                    emb_j = items[indices[j]]["embedding"]
                    if _cosine_sim(emb_i, emb_j) >= threshold:
                        cluster.append(j)
                        assigned[j] = True

                if len(cluster) < 2:
                    continue

                gid = uuid.uuid4()
                for c in cluster:
                    real_idx = indices[c]
                    items[real_idx]["group_id"] = gid
                    updates.append((items[real_idx]["id"], gid))
                visual_groups += 1
                visual_items += len(cluster)

        logger.info(
            "Pass 2 (visual similarity, threshold=%.2f): %d groups, %d items",
            threshold, visual_groups, visual_items,
        )

        total_groups = groups_assigned + visual_groups
        total_items = items_grouped + visual_items
        logger.info(
            "Total: %d groups, %d items grouped out of %d",
            total_groups, total_items, len(items),
        )

        if dry_run:
            logger.info("Dry run — no database changes made")
        else:
            # Clear existing group assignments first
            await session.execute(
                text("UPDATE catalog_items SET product_group_id = NULL")
            )

            batch_size = 500
            for i in range(0, len(updates), batch_size):
                batch = updates[i : i + batch_size]
                for item_id, gid in batch:
                    await session.execute(
                        text(
                            "UPDATE catalog_items SET product_group_id = :gid WHERE id = :id"
                        ),
                        {"gid": str(gid), "id": item_id},
                    )
                await session.commit()
                logger.info("Committed batch %d/%d", i + batch_size, len(updates))

            await session.commit()
            logger.info("All updates committed")

    await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description="Catalog deduplication")
    parser.add_argument(
        "--threshold", type=float, default=0.92,
        help="Cosine similarity threshold for visual grouping (default: 0.92)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Analyze groups without writing to database",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    asyncio.run(run_dedup(threshold=args.threshold, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
