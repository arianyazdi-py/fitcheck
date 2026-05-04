import logging

import torch
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.embedding_service import (
    embed_image,
    embed_text,
)

logger = logging.getLogger(__name__)

VISUAL_WEIGHT = 0.5
TEXT_WEIGHT = 0.5
CONFIDENCE_THRESHOLD = 0.40
TOP_K_VISUAL = 250
MAX_RESULTS = 10
QUALITY_BOOST_MAX = 0.05

CATEGORY_MAP: dict[str, str] = {
    "jacket": "outerwear",
    "coat": "outerwear",
    "blazer": "outerwear",
    "parka": "outerwear",
    "vest": "outerwear",
    "bomber": "outerwear",
    "windbreaker": "outerwear",
    "t-shirt": "tops",
    "tee": "tops",
    "shirt": "tops",
    "sweatshirt": "tops",
    "hoodie": "tops",
    "sweater": "tops",
    "polo": "tops",
    "tank top": "tops",
    "blouse": "tops",
    "jeans": "bottoms",
    "pants": "bottoms",
    "trousers": "bottoms",
    "shorts": "bottoms",
    "joggers": "bottoms",
    "sweatpants": "bottoms",
    "chinos": "bottoms",
    "cargo pants": "bottoms",
    "sneakers": "footwear",
    "boots": "footwear",
    "shoes": "footwear",
    "loafers": "footwear",
    "sandals": "footwear",
}


def _map_category(gpt_category: str) -> str | None:
    """Map a GPT-4o category name to a Grailed category prefix."""
    cat = gpt_category.lower().strip()
    if cat in CATEGORY_MAP:
        return CATEGORY_MAP[cat]
    for key, prefix in CATEGORY_MAP.items():
        if key in cat or cat in key:
            return prefix
    return None


def _compute_weights(crop_coverage: float | None) -> tuple[float, float]:
    """Shift visual/text weight based on how much of the image the crop covers.

    Small crops (occluded items) lean on text; large crops lean on visual.
    Returns (visual_weight, text_weight) summing to 1.0.
    """
    if crop_coverage is None:
        return (VISUAL_WEIGHT, TEXT_WEIGHT)
    coverage = max(0.0, min(1.0, crop_coverage))
    text_w = max(0.25, 0.7 - 0.45 * coverage)
    visual_w = 1.0 - text_w
    return (visual_w, text_w)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    ta = torch.tensor(a)
    tb = torch.tensor(b)
    return torch.nn.functional.cosine_similarity(
        ta.unsqueeze(0), tb.unsqueeze(0)
    ).item()


async def match_image(
    image_bytes: bytes,
    session: AsyncSession,
    detail_description: str | None = None,
    category_filter: str | None = None,
    top_k: int = MAX_RESULTS,
    crop_coverage: float | None = None,
) -> dict:
    """
    Hybrid catalog matching:
    1. FashionCLIP embedding → pgvector ANN search for top visual candidates
    2. Re-rank by blended visual/text similarity (weights adapt to crop size)
    3. Return matches above confidence threshold
    """
    v_weight, t_weight = _compute_weights(crop_coverage)
    logger.info(
        "Starting catalog match, image size=%d bytes, crop_coverage=%s, weights=(visual=%.2f, text=%.2f)",
        len(image_bytes), f"{crop_coverage:.2f}" if crop_coverage is not None else "N/A",
        v_weight, t_weight,
    )

    image_emb = embed_image(image_bytes)
    logger.info("Image embedding generated (dim=%d)", len(image_emb))

    emb_str = "[" + ",".join(str(x) for x in image_emb) + "]"

    cat_prefix = None
    if category_filter:
        cat_prefix = _map_category(category_filter)
        if cat_prefix:
            logger.info("Category filter: %s → %s%%", category_filter, cat_prefix)

    candidates = await _visual_search(session, emb_str, cat_prefix)

    if not candidates and cat_prefix:
        logger.info("No results with category filter, retrying unfiltered")
        candidates = await _visual_search(session, emb_str, None)

    logger.info("Visual search returned %d candidates", len(candidates))

    if not candidates:
        return {"matches": [], "fallback": True}

    query_text_emb = None
    if detail_description:
        query_text_emb = embed_text(detail_description)

    scored = []
    for c in candidates:
        visual_sim = float(c["visual_similarity"])

        text_sim = 0.0
        if query_text_emb and c["text_embedding"]:
            raw_emb = c["text_embedding"]
            if isinstance(raw_emb, str):
                candidate_text_emb = [float(x) for x in raw_emb.strip("[]").split(",")]
            else:
                candidate_text_emb = list(raw_emb)
            text_sim = _cosine_similarity(query_text_emb, candidate_text_emb)
            combined = v_weight * visual_sim + t_weight * text_sim
        else:
            combined = visual_sim

        quality_score = float(c.get("data_quality_score") or 0.5)
        boost = QUALITY_BOOST_MAX * (quality_score - 0.5) * 2
        final_confidence = combined + boost

        scored.append({
            "catalog_item_id": str(c["id"]),
            "brand": c["brand"],
            "product_name": c["product_name"],
            "season": c["season"] or "",
            "category": c["category"] or "",
            "confidence": round(final_confidence, 4),
            "visual_score": round(visual_sim, 4),
            "text_score": round(text_sim, 4),
            "image_url": c["image_url"] or "",
            "source": c["source"],
            "product_group_id": c.get("product_group_id"),
        })

    scored.sort(key=lambda x: x["confidence"], reverse=True)

    # Collapse by product_group_id — keep highest-scoring per group
    seen_groups: dict[str, int] = {}
    collapsed: list[dict] = []
    for item in scored:
        gid = item.get("product_group_id")
        if gid and str(gid) in seen_groups:
            continue
        if gid:
            seen_groups[str(gid)] = len(collapsed)
        collapsed.append(item)

    collapsed = collapsed[:top_k]

    above_threshold = [m for m in collapsed if m["confidence"] >= CONFIDENCE_THRESHOLD]
    fallback = len(above_threshold) == 0

    matches = above_threshold if above_threshold else collapsed[:3]

    # Fetch sibling images for grouped matches
    for match in matches:
        gid = match.get("product_group_id")
        if gid:
            siblings = await _fetch_sibling_images(
                session, gid, match["catalog_item_id"]
            )
            match["sibling_images"] = siblings
        else:
            match["sibling_images"] = []

    # Strip internal fields before returning
    for match in matches:
        match.pop("product_group_id", None)

    logger.info(
        "Match complete: %d above threshold (%.2f), fallback=%s, top score=%.4f",
        len(above_threshold),
        CONFIDENCE_THRESHOLD,
        fallback,
        collapsed[0]["confidence"] if collapsed else 0,
    )

    return {"matches": matches, "fallback": fallback}


async def _fetch_sibling_images(
    session: AsyncSession, group_id, matched_item_id: str
) -> list[str]:
    """Fetch image URLs for other items in the same product group."""
    q = text("""
        SELECT image_url FROM catalog_items
        WHERE product_group_id = cast(:gid AS uuid)
          AND id != cast(:mid AS uuid)
          AND image_url IS NOT NULL
        LIMIT 5
    """)
    result = await session.execute(
        q, {"gid": str(group_id), "mid": matched_item_id}
    )
    return [row[0] for row in result.fetchall()]


async def _visual_search(
    session: AsyncSession, emb_str: str, cat_prefix: str | None
) -> list:
    if cat_prefix:
        q = text("""
            SELECT
                id, brand, product_name, season, category,
                detail_description, image_url, image_path, source,
                image_embedding, text_embedding, data_quality_score,
                product_group_id,
                1 - (image_embedding <=> cast(:embedding AS vector)) AS visual_similarity
            FROM catalog_items
            WHERE image_embedding IS NOT NULL
              AND category LIKE :cat_prefix
            ORDER BY image_embedding <=> cast(:embedding AS vector)
            LIMIT :limit
        """)
        result = await session.execute(
            q, {"embedding": emb_str, "cat_prefix": f"{cat_prefix}%", "limit": TOP_K_VISUAL}
        )
    else:
        q = text("""
            SELECT
                id, brand, product_name, season, category,
                detail_description, image_url, image_path, source,
                image_embedding, text_embedding, data_quality_score,
                product_group_id,
                1 - (image_embedding <=> cast(:embedding AS vector)) AS visual_similarity
            FROM catalog_items
            WHERE image_embedding IS NOT NULL
            ORDER BY image_embedding <=> cast(:embedding AS vector)
            LIMIT :limit
        """)
        result = await session.execute(
            q, {"embedding": emb_str, "limit": TOP_K_VISUAL}
        )

    return result.mappings().all()
