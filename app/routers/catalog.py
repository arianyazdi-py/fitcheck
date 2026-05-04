import io
import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_session
from app.db.models import CatalogItem
from app.models.schemas import CatalogStats, MatchResponse
from app.services.catalog_service import match_image
from app.services.detection_service import detect_clothing
from app.services.openai_service import analyze_image

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/catalog", tags=["catalog"])

MAX_RESULTS = 10


def _crop_item(image_bytes: bytes, bbox: list[float], padding: float = 0.03) -> bytes | None:
    """Crop an image region using normalized [top, left, bottom, right] bbox.

    Adds small padding around the detection to capture context the detector
    may have clipped.
    """
    if len(bbox) != 4:
        return None
    top, left, bottom, right = bbox
    if not all(0.0 <= v <= 1.0 for v in bbox) or top >= bottom or left >= right:
        return None

    top = max(0.0, top - padding)
    left = max(0.0, left - padding)
    bottom = min(1.0, bottom + padding)
    right = min(1.0, right + padding)

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    crop_box = (int(left * w), int(top * h), int(right * w), int(bottom * h))
    cropped = img.crop(crop_box)

    if cropped.width < 20 or cropped.height < 20:
        return None

    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


_ZONE_MAP: dict[str, str] = {
    "jacket": "outerwear", "coat": "outerwear", "blazer": "outerwear",
    "parka": "outerwear", "bomber": "outerwear", "vest": "outerwear",
    "t-shirt": "tops", "shirt": "tops", "sweater": "tops", "hoodie": "tops",
    "sweatshirt": "tops", "polo": "tops", "tank top": "tops", "blouse": "tops",
    "jeans": "bottoms", "pants": "bottoms", "trousers": "bottoms",
    "shorts": "bottoms", "joggers": "bottoms", "skirt": "bottoms",
    "sneakers": "footwear", "boots": "footwear", "shoes": "footwear",
    "loafers": "footwear", "sandals": "footwear",
    "hat": "headwear", "cap": "headwear", "beanie": "headwear",
    "bag": "accessories", "belt": "accessories", "scarf": "accessories",
    "sunglasses": "accessories", "tie": "accessories",
}


def _detection_zone(det_label: str, category: str) -> str:
    """Map a detection label to a body zone for deduplication."""
    for text in (det_label.lower(), category.lower()):
        if text in _ZONE_MAP:
            return _ZONE_MAP[text]
        for key, zone in _ZONE_MAP.items():
            if key in text:
                return zone
    return det_label.lower()


def _item_description(item: dict) -> str:
    """Build a text description from a GPT-4o item dict, emphasizing color."""
    color = item.get("color", "")
    category = item.get("category", "")
    material = item.get("material", "")
    style = item.get("style", "")
    brand = item.get("brand", "")
    pattern = item.get("pattern", "")

    parts = [
        p for p in [color, material, style, pattern, category]
        if p and p.lower() not in ("unknown", "solid")
    ]
    if brand and brand.lower() != "unknown":
        parts.insert(0, brand)

    if color and color.lower() != "unknown":
        parts.append(f"{color} colored")

    details = item.get("details", [])
    if details:
        parts.extend(details[:3])

    return " ".join(parts).strip()


def _match_detection_to_item(det_label: str, items: list[dict]) -> dict | None:
    """Find the GPT-4o item that best matches a detection label."""
    det_lower = det_label.lower()
    for item in items:
        cat = item.get("category", "").lower()
        if cat == det_lower or det_lower in cat or cat in det_lower:
            return item
    # Fuzzy: check if any word overlaps
    det_words = set(det_lower.replace("-", " ").split())
    for item in items:
        cat_words = set(item.get("category", "").lower().replace("-", " ").split())
        if det_words & cat_words:
            return item
    return None


@router.post("/match", response_model=MatchResponse)
async def match_outfit(
    image: UploadFile = File(...),
    items_json: str | None = Form(None),
    session: AsyncSession = Depends(get_session),
):
    if image.content_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    contents = await image.read()
    if len(contents) < 1024:
        raise HTTPException(status_code=400, detail="Image too small.")
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large.")

    logger.info("POST /catalog/match — file=%s, size=%d", image.filename, len(contents))

    # Parse pre-analyzed GPT-4o items (for descriptions/categories)
    gpt_items: list[dict] = []
    if items_json:
        try:
            parsed = json.loads(items_json)
            gpt_items = parsed if isinstance(parsed, list) else parsed.get("items", [])
            logger.info("Received %d pre-analyzed items from GPT-4o", len(gpt_items))
        except (json.JSONDecodeError, AttributeError) as e:
            logger.warning("Failed to parse items_json: %s", e)

    # Run Grounding DINO for precise bounding boxes
    detections = []
    try:
        detections = detect_clothing(contents)
        logger.info("Grounding DINO detected %d items", len(detections))
    except Exception as e:
        logger.warning("Detection model failed, will fall back to GPT-4o bboxes: %s", e)

    # If detection model found items, use those bboxes
    if detections:
        all_matches = []
        any_above_threshold = False
        matched_zones: set[str] = set()

        for i, det in enumerate(detections):
            bbox = det["bbox"]
            det_label = det["label"]
            logger.info(
                "Detection %d: %s (conf=%.2f, bbox=%s)",
                i + 1, det_label, det["confidence"], bbox,
            )

            matched_item = _match_detection_to_item(det_label, gpt_items)
            category_filter = (
                matched_item.get("category") if matched_item else det_label
            )

            zone = _detection_zone(det_label, category_filter or "")
            if zone in matched_zones:
                logger.info("Detection %d: skipping, zone '%s' already matched", i + 1, zone)
                continue

            crop_coverage = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if crop_coverage < 0.02:
                logger.info("Detection %d: skipping, crop too small (coverage=%.3f)", i + 1, crop_coverage)
                continue
            if crop_coverage > 0.70:
                logger.info("Detection %d: skipping, covers whole image (coverage=%.2f)", i + 1, crop_coverage)
                continue

            crop_bytes = _crop_item(contents, bbox)
            if not crop_bytes:
                logger.info("Detection %d: crop failed, skipping", i + 1)
                continue

            logger.info("Cropped detection %d: %d bytes (coverage=%.2f)", i + 1, len(crop_bytes), crop_coverage)

            desc = _item_description(matched_item) if matched_item else det_label

            try:
                result = await match_image(
                    crop_bytes,
                    session,
                    detail_description=desc or None,
                    category_filter=category_filter or None,
                    top_k=3,
                    crop_coverage=crop_coverage,
                )
            except Exception as e:
                logger.exception("Match failed for detection %d", i + 1)
                continue

            matched_zones.add(zone)
            if not result["fallback"]:
                any_above_threshold = True
            for m in result["matches"]:
                m["detected_label"] = det_label
            all_matches.extend(result["matches"])

        if all_matches:
            seen_ids = set()
            unique_matches = []
            for m in all_matches:
                if m["catalog_item_id"] not in seen_ids:
                    seen_ids.add(m["catalog_item_id"])
                    unique_matches.append(m)

            unique_matches.sort(key=lambda x: x["confidence"], reverse=True)
            unique_matches = unique_matches[:MAX_RESULTS]

            logger.info(
                "Detection-based match: %d unique items, fallback=%s",
                len(unique_matches), not any_above_threshold,
            )
            return {"matches": unique_matches, "fallback": not any_above_threshold}

    # Fallback: use GPT-4o items with their bboxes (or re-analyze)
    if not gpt_items:
        try:
            analysis = await analyze_image(contents, image.content_type)
            gpt_items = analysis.get("items", [])
        except Exception as e:
            logger.warning("GPT-4o analysis failed, falling back to full-image match: %s", e)

    if not gpt_items:
        try:
            result = await match_image(contents, session)
        except Exception as e:
            logger.exception("Catalog match failed")
            raise HTTPException(status_code=500, detail=f"Match failed: {str(e)}")
        return result

    all_matches = []
    any_above_threshold = False

    for i, item in enumerate(gpt_items):
        category = item.get("category", "")
        bbox = item.get("bbox", [])
        desc = _item_description(item)
        logger.info("GPT item %d: %s (bbox=%s)", i + 1, category, bbox)

        crop_bytes = _crop_item(contents, bbox) if bbox else None
        match_bytes = crop_bytes or contents

        try:
            result = await match_image(
                match_bytes,
                session,
                detail_description=desc or None,
                category_filter=category or None,
                top_k=3,
            )
        except Exception as e:
            logger.exception("Match failed for item %d", i + 1)
            continue

        if not result["fallback"]:
            any_above_threshold = True
        all_matches.extend(result["matches"])

    if not all_matches:
        logger.warning("Per-item matching returned no results, falling back to full-image match")
        try:
            return await match_image(contents, session)
        except Exception as e:
            logger.exception("Full-image fallback also failed")
            raise HTTPException(status_code=500, detail=f"Match failed: {str(e)}")

    seen_ids = set()
    unique_matches = []
    for m in all_matches:
        if m["catalog_item_id"] not in seen_ids:
            seen_ids.add(m["catalog_item_id"])
            unique_matches.append(m)

    unique_matches.sort(key=lambda x: x["confidence"], reverse=True)
    unique_matches = unique_matches[:MAX_RESULTS]

    fallback = not any_above_threshold
    logger.info("Combined match: %d unique items, fallback=%s", len(unique_matches), fallback)

    return {"matches": unique_matches, "fallback": fallback}


@router.get("/stats", response_model=CatalogStats)
async def catalog_stats(session: AsyncSession = Depends(get_session)):
    total = await session.scalar(select(func.count(CatalogItem.id)))

    brand_counts = await session.execute(
        select(CatalogItem.brand, func.count(CatalogItem.id))
        .group_by(CatalogItem.brand)
        .order_by(func.count(CatalogItem.id).desc())
    )
    brand_data = brand_counts.all()

    return CatalogStats(
        total_items=total or 0,
        brands=[row[0] for row in brand_data],
        items_per_brand={row[0]: row[1] for row in brand_data},
    )
