"""
Catalog ingestion pipeline — Grailed edition.

Ingests sold Grailed listings into the catalog database. Uses seller titles
as product names (no GPT-4o needed), FashionCLIP for visual embeddings,
and sentence-transformers for text embeddings.

Usage:
    # Scrape Grailed and ingest in one shot:
    python -m app.ingestion.ingest --scrape --brands Balenciaga "Rick Owens"

    # Ingest from previously scraped JSON files:
    python -m app.ingestion.ingest --data-dir scraped_data

    # Ingest a single JSON file:
    python -m app.ingestion.ingest --file scraped_data/balenciaga.json
"""

import argparse
import asyncio
import io
import math
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import CatalogItem
from app.services.embedding_service import embed_image, embed_text
from app.services.detection_service import detect_clothing
from app.ingestion.scraper import scrape_all_brands, TIER_1_BRANDS, CLOTHING_CATEGORIES
from app.ingestion.quality_score import compute_quality_score

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://fitcheck:fitcheck@localhost:5432/fitcheck",
)

CATALOG_IMAGES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "catalog_images"
)


def clean_title(title: str, brand: str) -> str:
    """Clean a Grailed seller title into a usable product name.

    Removes brand prefix (sellers often include it), sizes, price mentions,
    and other noise while keeping the product description.
    """
    cleaned = title.strip()

    # Noise words first (before brand strip so "NWT Balenciaga ..." works)
    cleaned = re.sub(
        r"\b(NWT|NWOT|NWB|BNWT|BNIB|DS|DEADSTOCK|FINALDROP|FINAL\s*DROP|PRICE\s*DROP|NEW\s*WITH\s*TAGS?|WITH\s*TAGS?)\b",
        "", cleaned, flags=re.IGNORECASE,
    )

    # Brand prefix (re-run after noise word removal)
    brand_patterns = [
        re.escape(brand),
        re.escape(brand.upper()),
        re.escape(brand.lower()),
    ]
    for pat in brand_patterns:
        cleaned = re.sub(rf"^\s*{pat}\s*[-–—:]*\s*", "", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\bVintage\s+" + re.escape(brand) + r"\b", "Vintage", cleaned, flags=re.IGNORECASE)

    # "Size XX" / "Sz XX" phrases (e.g. "Size 48", "Size Medium", "Sz L")
    cleaned = re.sub(r"\b(sz|size)\s*[\w/]+\b", "", cleaned, flags=re.IGNORECASE)

    # Spelled-out sizes only at end of title or after separators (not mid-phrase
    # like "Medium Fit" or "Large Cargos" where it's a product descriptor)
    cleaned = re.sub(r"[\s,|/*-]+(x-?small|small|medium|large|x-?large|xx-?large)\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(x-?small|small|medium|large|x-?large|xx-?large)\s*$", "", cleaned, flags=re.IGNORECASE)

    # Abbreviated sizes at word boundaries (only strip when isolated, not inside words)
    cleaned = re.sub(r"(?<![a-zA-Z])\b(XXS|XS|XL|XXL|XXXL)\b(?![a-zA-Z])", "", cleaned, flags=re.IGNORECASE)

    # EU/IT numeric sizes (44–62) at end of title or after punctuation
    cleaned = re.sub(r"[\s,|/*-]*\b(4[4-9]|5[0-9]|6[0-2])\s*$", "", cleaned)
    # EU sizes preceded by "IT" or standalone after a separator mid-title
    cleaned = re.sub(r"\bIT\s*(4[4-9]|5[0-9]|6[0-2])\b", "", cleaned, flags=re.IGNORECASE)

    # US numeric sizes (26–42) at end of title
    cleaned = re.sub(r"[\s,|/*-]*\b(2[6-9]|3[0-9]|4[0-2])\s*$", "", cleaned)

    # Price mentions
    cleaned = re.sub(r"\$\d+", "", cleaned)

    # Measurement mentions
    cleaned = re.sub(r"\b\d{2,3}\s*(cm|mm|in|inches)\b", "", cleaned, flags=re.IGNORECASE)

    # Condition/listing noise
    cleaned = re.sub(r"\b(NEW|BRAND\s*NEW|MINT|WORN\s*ONCE|RARE|AUTHENTIC|GUARANTEED|100%\s*AUTHENTIC)\b", "", cleaned, flags=re.IGNORECASE)

    # Clean up trailing punctuation and separators left behind
    cleaned = re.sub(r"\s*[|/,*\-–—:]+\s*$", "", cleaned)
    cleaned = re.sub(r"^\s*[|/,*\-–—:]+\s*", "", cleaned)
    cleaned = re.sub(r"\s*\(\s*\)\s*", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if not cleaned:
        return title.strip()

    return cleaned


def score_title(title: str, brand: str) -> int:
    """Score a listing title for quality — higher is better."""
    score = 0
    lower = title.lower()
    brand_lower = brand.lower()

    if brand_lower in lower:
        score += 1

    season_patterns = [r'\b(SS|FW|AW)\d{2,4}\b', r'\b(spring|fall|winter|summer)\b',
                       r'\b20\d{2}\b', r'\b(pre-fall|resort|cruise)\b']
    for pat in season_patterns:
        if re.search(pat, lower):
            score += 2
            break

    garment_words = ["jacket", "coat", "pants", "jeans", "shirt", "hoodie",
                     "sweater", "sneakers", "boots", "tee", "shorts", "vest",
                     "blazer", "parka", "bomber", "cardigan", "dress", "skirt",
                     "trousers", "sweatshirt", "polo", "tank"]
    if any(w in lower for w in garment_words):
        score += 2

    words = len(title.split())
    if 3 <= words <= 10:
        score += 2
    elif words > 10:
        score += 1

    if title[0].isupper():
        score += 1

    return score


def crop_primary_item(image_bytes: bytes) -> bytes:
    """Detect the largest clothing item in a catalog image and return a crop.

    Falls back to the original image if detection fails or finds nothing.
    """
    try:
        detections = detect_clothing(image_bytes)
    except Exception as e:
        logger.debug("Detection failed, using full image: %s", e)
        return image_bytes

    if not detections:
        return image_bytes

    from PIL import Image as PILImage

    # Pick the detection with the largest bounding box area
    best = max(
        detections,
        key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
    )
    top, left, bottom, right = best["bbox"]

    # Add padding for context
    padding = 0.03
    top = max(0.0, top - padding)
    left = max(0.0, left - padding)
    bottom = min(1.0, bottom + padding)
    right = min(1.0, right + padding)

    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    crop_box = (int(left * w), int(top * h), int(right * w), int(bottom * h))
    cropped = img.crop(crop_box)

    if cropped.width < 20 or cropped.height < 20:
        return image_bytes

    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=90)
    logger.debug("Cropped to %s (%.0f%% of image)", best["label"],
                 100 * (bottom - top) * (right - left))
    return buf.getvalue()


async def download_image(
    client: httpx.AsyncClient, url: str, save_dir: str, filename: str
) -> bytes | None:
    try:
        resp = await client.get(url, follow_redirects=True, timeout=30.0)
        if resp.status_code != 200:
            logger.warning("Failed to download %s: HTTP %d", url, resp.status_code)
            return None

        content_type = resp.headers.get("content-type", "")
        if content_type and not content_type.startswith("image/"):
            logger.warning("Not an image: %s (%s)", url, content_type)
            return None

        image_bytes = resp.content
        if len(image_bytes) < 1024:
            logger.warning("Image too small (%d bytes): %s", len(image_bytes), url)
            return None

        save_path = os.path.join(save_dir, filename)
        os.makedirs(save_dir, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(image_bytes)

        return image_bytes
    except Exception as e:
        logger.error("Download error for %s: %s", url, e)
        return None


async def ingest_listings(
    listings: list[dict],
    session: AsyncSession,
    skip_existing: bool = True,
    delay: float = 0.5,
) -> dict:
    stats = {"processed": 0, "skipped": 0, "failed": 0, "ingested": 0}
    http_client = httpx.AsyncClient(timeout=30.0)

    try:
        for i, listing in enumerate(listings):
            brand = listing["brand"]
            title = listing["title"]
            grailed_id = listing.get("grailed_id", "")
            image_url = listing["image_url"]
            season = listing.get("season", "")
            category = listing.get("category", "clothing")

            product_name = clean_title(title, brand)
            logger.info(
                "[%d/%d] %s — %s",
                i + 1, len(listings), brand, product_name,
            )

            if skip_existing:
                existing = await session.execute(
                    text("SELECT id FROM catalog_items WHERE image_url = :url LIMIT 1"),
                    {"url": image_url},
                )
                if existing.first():
                    stats["skipped"] += 1
                    continue

            brand_slug = brand.lower().replace(" ", "-")
            img_filename = f"grailed_{grailed_id}.jpg"
            save_dir = os.path.join(CATALOG_IMAGES_DIR, brand_slug)
            image_bytes = await download_image(http_client, image_url, save_dir, img_filename)

            if not image_bytes:
                stats["failed"] += 1
                continue

            embed_bytes = crop_primary_item(image_bytes)

            try:
                image_emb = embed_image(embed_bytes)
            except Exception as e:
                logger.error("Image embedding failed for %s: %s", product_name, e)
                stats["failed"] += 1
                continue

            if not image_emb or any(math.isnan(v) for v in image_emb):
                logger.warning("Empty/NaN image embedding, skipping: %s", product_name)
                stats["failed"] += 1
                continue

            detail_description = f"{brand} {product_name}"
            if season:
                detail_description = f"{brand} {season} {product_name}"

            text_emb = None
            try:
                text_emb = embed_text(detail_description)
                if text_emb and any(math.isnan(v) for v in text_emb):
                    logger.warning("NaN in text embedding for: %s", product_name)
                    text_emb = None
            except Exception as e:
                logger.error("Text embedding failed: %s", e)

            quality = compute_quality_score(
                brand=brand,
                product_name=product_name,
                season=season,
                category=category,
                has_image_embedding=bool(image_emb),
                image_path=os.path.join(save_dir, img_filename),
                title=title,
            )

            item = CatalogItem(
                id=uuid.uuid4(),
                brand=brand,
                product_name=product_name,
                season=season,
                category=category,
                detail_description=detail_description,
                image_url=image_url,
                image_path=os.path.join(save_dir, img_filename),
                image_embedding=image_emb,
                text_embedding=text_emb,
                source="grailed",
                data_quality_score=quality,
            )
            session.add(item)
            stats["ingested"] += 1
            stats["processed"] += 1

            if stats["ingested"] % 10 == 0:
                await session.commit()
                logger.info("Committed batch — %d ingested so far", stats["ingested"])

            await asyncio.sleep(delay)

        await session.commit()
    finally:
        await http_client.aclose()

    return stats


async def ingest_ebay_listings(
    listings: list[dict],
    session: AsyncSession,
    searched_brand: str,
    skip_existing: bool = True,
    delay: float = 0.5,
) -> dict:
    """Ingest pre-filtered eBay listings into the catalog."""
    from app.ingestion.quality_filter import filter_listings

    filtered, filter_stats = filter_listings(listings, searched_brand)
    logger.info("After quality filter: %d/%d passed", len(filtered), len(listings))

    stats = {"processed": 0, "skipped": 0, "failed": 0, "ingested": 0, "filtered_out": len(listings) - len(filtered)}
    http_client = httpx.AsyncClient(timeout=30.0)

    try:
        for i, listing in enumerate(filtered):
            brand = listing["brand"]
            title = listing["title"]
            item_id = listing.get("item_id", "")
            image_url = listing["image_url"]
            season = listing.get("season", "")
            category = listing.get("category", "clothing")
            model = listing.get("model", "")

            product_name = model if model else clean_title(title, brand)
            logger.info(
                "[%d/%d] %s — %s",
                i + 1, len(filtered), brand, product_name,
            )

            if skip_existing:
                existing = await session.execute(
                    text("SELECT id FROM catalog_items WHERE image_url = :url LIMIT 1"),
                    {"url": image_url},
                )
                if existing.first():
                    stats["skipped"] += 1
                    continue

            brand_slug = brand.lower().replace(" ", "-")
            img_filename = f"ebay_{item_id}.jpg"
            save_dir = os.path.join(CATALOG_IMAGES_DIR, brand_slug)
            image_bytes = await download_image(http_client, image_url, save_dir, img_filename)

            if not image_bytes:
                stats["failed"] += 1
                continue

            try:
                detections = detect_clothing(image_bytes)
            except Exception:
                detections = []

            if not detections:
                logger.info("  No clothing detected, skipping: %s", product_name)
                stats["failed"] += 1
                continue

            embed_bytes = crop_primary_item(image_bytes)

            try:
                image_emb = embed_image(embed_bytes)
            except Exception as e:
                logger.error("Image embedding failed for %s: %s", product_name, e)
                stats["failed"] += 1
                continue

            if not image_emb or any(math.isnan(v) for v in image_emb):
                logger.warning("Empty/NaN image embedding, skipping: %s", product_name)
                stats["failed"] += 1
                continue

            detail_description = f"{brand} {product_name}"
            if season:
                detail_description = f"{brand} {season} {product_name}"

            text_emb = None
            try:
                text_emb = embed_text(detail_description)
                if text_emb and any(math.isnan(v) for v in text_emb):
                    logger.warning("NaN in text embedding for: %s", product_name)
                    text_emb = None
            except Exception as e:
                logger.error("Text embedding failed: %s", e)

            quality = compute_quality_score(
                brand=brand,
                product_name=product_name,
                season=season,
                category=category,
                has_image_embedding=bool(image_emb),
                image_path=os.path.join(save_dir, img_filename),
                title=title,
            )

            item = CatalogItem(
                id=uuid.uuid4(),
                brand=brand,
                product_name=product_name,
                season=season,
                category=category,
                detail_description=detail_description,
                image_url=image_url,
                image_path=os.path.join(save_dir, img_filename),
                image_embedding=image_emb,
                text_embedding=text_emb,
                source="ebay",
                data_quality_score=quality,
            )
            session.add(item)
            stats["ingested"] += 1
            stats["processed"] += 1

            if stats["ingested"] % 10 == 0:
                await session.commit()
                logger.info("Committed batch — %d ingested so far", stats["ingested"])

            await asyncio.sleep(delay)

        await session.commit()
    finally:
        await http_client.aclose()

    return stats


async def run_ebay_ingestion(
    data_dir: str | None = None,
    scrape_first: bool = False,
    brands: list[str] | None = None,
    max_pages: int = 5,
    delay: float = 0.5,
):
    """Run the eBay ingestion pipeline: scrape then ingest."""
    from app.ingestion.ebay_scraper import scrape_all_brands as scrape_ebay

    start_time = time.time()
    output_dir = data_dir or "scraped_data/ebay"

    if scrape_first:
        logger.info("Starting eBay scrape for brands: %s", brands or "all Tier 1")
        await scrape_ebay(
            output_dir=output_dir,
            brands=brands,
            max_pages=max_pages,
            delay=1.0,
        )

    data_path = Path(output_dir)
    if not data_path.exists():
        logger.error("No eBay data directory found: %s", output_dir)
        return

    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    total_stats = {"processed": 0, "skipped": 0, "failed": 0, "ingested": 0, "filtered_out": 0}

    async with session_factory() as session:
        for json_file in sorted(data_path.glob("*.json")):
            with open(json_file) as f:
                listings = json.load(f)

            brand_name = json_file.stem.replace("_", " ").title()
            brand_match = next(
                (b for b in (brands or TIER_1_BRANDS) if b.lower().replace(" ", "_").replace("'", "") == json_file.stem),
                brand_name,
            )

            logger.info("Ingesting %d eBay listings for %s", len(listings), brand_match)
            stats = await ingest_ebay_listings(
                listings, session, searched_brand=brand_match, delay=delay,
            )

            for k in total_stats:
                total_stats[k] += stats.get(k, 0)

    await engine.dispose()

    elapsed = time.time() - start_time
    logger.info(
        "eBay ingestion complete in %.1fs — ingested=%d, skipped=%d, failed=%d, filtered_out=%d",
        elapsed, total_stats["ingested"], total_stats["skipped"],
        total_stats["failed"], total_stats["filtered_out"],
    )


async def run_jv_ingestion(
    data_dir: str | None = None,
    scrape_first: bool = False,
    brands: list[str] | None = None,
    delay: float = 0.5,
):
    """Run the James Veloria ingestion pipeline: scrape then ingest."""
    from app.ingestion.jv_scraper import scrape_james_veloria

    start_time = time.time()
    output_dir = data_dir or "scraped_data/jamesveloria"

    if scrape_first:
        logger.info("Starting James Veloria scrape for brands: %s", brands or "all")
        await scrape_james_veloria(
            output_dir=output_dir,
            brands=brands,
            enrich_images=True,
            delay=1.0,
        )

    data_path = Path(output_dir)
    if not data_path.exists():
        logger.error("No James Veloria data directory found: %s", output_dir)
        return

    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    total_stats = {"processed": 0, "skipped": 0, "failed": 0, "ingested": 0}
    http_client = httpx.AsyncClient(timeout=30.0)

    try:
        async with session_factory() as session:
            for json_file in sorted(data_path.glob("*.json")):
                with open(json_file) as f:
                    listings = json.load(f)

                brand_name = json_file.stem.replace("_", " ").replace("and", "&").title()
                logger.info("Ingesting %d James Veloria listings for %s", len(listings), brand_name)

                for i, listing in enumerate(listings):
                    brand = listing.get("brand", brand_name)
                    product_name = listing.get("product_name", listing.get("title", ""))
                    image_url = listing.get("image_url", "")
                    season = listing.get("season", "")

                    if not product_name or not image_url:
                        total_stats["failed"] += 1
                        continue

                    logger.info("[%d/%d] %s — %s", i + 1, len(listings), brand, product_name)

                    existing = await session.execute(
                        text("SELECT id FROM catalog_items WHERE image_url = :url LIMIT 1"),
                        {"url": image_url},
                    )
                    if existing.first():
                        total_stats["skipped"] += 1
                        continue

                    brand_slug = brand.lower().replace(" ", "-").replace("&", "and")
                    img_filename = f"jv_{i}_{brand_slug}.jpg"
                    save_dir = os.path.join(CATALOG_IMAGES_DIR, brand_slug)
                    image_bytes = await download_image(http_client, image_url, save_dir, img_filename)

                    if not image_bytes:
                        total_stats["failed"] += 1
                        continue

                    try:
                        detections = detect_clothing(image_bytes)
                    except Exception:
                        detections = []

                    if not detections:
                        logger.info("  No clothing detected, skipping: %s", product_name)
                        total_stats["failed"] += 1
                        continue

                    embed_bytes = crop_primary_item(image_bytes)

                    try:
                        image_emb = embed_image(embed_bytes)
                    except Exception as e:
                        logger.error("Image embedding failed for %s: %s", product_name, e)
                        total_stats["failed"] += 1
                        continue

                    if not image_emb or any(math.isnan(v) for v in image_emb):
                        total_stats["failed"] += 1
                        continue

                    detail_description = f"{brand} {product_name}"
                    if season:
                        detail_description = f"{brand} {season} {product_name}"

                    text_emb = None
                    try:
                        text_emb = embed_text(detail_description)
                        if text_emb and any(math.isnan(v) for v in text_emb):
                            text_emb = None
                    except Exception:
                        pass

                    quality = compute_quality_score(
                        brand=brand,
                        product_name=product_name,
                        season=season,
                        category="clothing",
                        has_image_embedding=bool(image_emb),
                        image_path=os.path.join(save_dir, img_filename),
                        title=product_name,
                    )

                    item = CatalogItem(
                        id=uuid.uuid4(),
                        brand=brand,
                        product_name=product_name,
                        season=season,
                        category="clothing",
                        detail_description=detail_description,
                        image_url=image_url,
                        image_path=os.path.join(save_dir, img_filename),
                        image_embedding=image_emb,
                        text_embedding=text_emb,
                        source="jamesveloria",
                        data_quality_score=quality,
                    )
                    session.add(item)
                    total_stats["ingested"] += 1
                    total_stats["processed"] += 1

                    if total_stats["ingested"] % 10 == 0:
                        await session.commit()
                        logger.info("Committed batch — %d ingested so far", total_stats["ingested"])

                    await asyncio.sleep(delay)

            await session.commit()
    finally:
        await http_client.aclose()

    await engine.dispose()

    elapsed = time.time() - start_time
    logger.info(
        "James Veloria ingestion complete in %.1fs — ingested=%d, skipped=%d, failed=%d",
        elapsed, total_stats["ingested"], total_stats["skipped"], total_stats["failed"],
    )


async def rescore_catalog():
    """Backfill data_quality_score for all existing catalog items."""
    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        result = await session.execute(
            text(
                "SELECT id, brand, product_name, season, category, image_path, "
                "image_embedding IS NOT NULL as has_emb FROM catalog_items"
            )
        )
        rows = result.fetchall()
        logger.info("Rescoring %d catalog items", len(rows))

        updated = 0
        for i, (row_id, brand, product_name, season, category, image_path, has_emb) in enumerate(rows):
            score = compute_quality_score(
                brand=brand,
                product_name=product_name,
                season=season or "",
                category=category or "",
                has_image_embedding=bool(has_emb),
                image_path=image_path,
                title=product_name,
            )
            await session.execute(
                text("UPDATE catalog_items SET data_quality_score = :score WHERE id = :id"),
                {"score": score, "id": row_id},
            )
            updated += 1

            if updated % 200 == 0:
                await session.commit()
                logger.info("[%d/%d] rescored", updated, len(rows))

        await session.commit()

    await engine.dispose()
    logger.info("Rescore complete: %d items updated", updated)


async def run_ingestion(
    data_dir: str | None = None,
    file_path: str | None = None,
    scrape_first: bool = False,
    brands: list[str] | None = None,
    max_listings: int = 200,
    pages: int = 5,
    delay: float = 0.5,
    clothing_only: bool = False,
):
    start_time = time.time()

    if scrape_first:
        cats = CLOTHING_CATEGORIES if clothing_only else None
        label = " (clothing only)" if clothing_only else ""
        logger.info("Starting Grailed scrape for brands: %s%s", brands or "all Tier 1", label)
        data_dir = data_dir or "scraped_data"
        scrape_all_brands(
            output_dir=data_dir,
            brands=brands,
            max_listings=max_listings,
            pages=pages,
            delay=1.5,
            categories=cats,
        )

    all_listings = []

    if file_path:
        with open(file_path) as f:
            all_listings = json.load(f)
        logger.info("Loaded %d listings from %s", len(all_listings), file_path)
    elif data_dir:
        data_path = Path(data_dir)
        for json_file in sorted(data_path.glob("*.json")):
            with open(json_file) as f:
                listings = json.load(f)
            all_listings.extend(listings)
            logger.info("Loaded %d listings from %s", len(listings), json_file.name)

    if not all_listings:
        logger.error("No listings to ingest. Provide --data-dir, --file, or --scrape.")
        return

    logger.info("Total listings to process: %d", len(all_listings))

    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        stats = await ingest_listings(all_listings, session, delay=delay)

    await engine.dispose()

    elapsed = time.time() - start_time
    logger.info(
        "Ingestion complete in %.1fs — ingested=%d, skipped=%d, failed=%d",
        elapsed, stats["ingested"], stats["skipped"], stats["failed"],
    )


async def reclean_titles():
    """Re-apply clean_title to all existing catalog items in the database."""
    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        result = await session.execute(
            text("SELECT id, brand, product_name, season FROM catalog_items")
        )
        rows = result.fetchall()
        logger.info("Re-cleaning titles for %d catalog items", len(rows))

        updated = 0
        for row_id, brand, product_name, season in rows:
            new_name = clean_title(product_name, brand)
            if new_name != product_name:
                detail = f"{brand} {new_name}"
                if season:
                    detail = f"{brand} {season} {new_name}"
                await session.execute(
                    text(
                        "UPDATE catalog_items SET product_name = :name, detail_description = :desc WHERE id = :id"
                    ),
                    {"name": new_name, "desc": detail, "id": row_id},
                )
                updated += 1

            if updated and updated % 500 == 0:
                await session.commit()
                logger.info("Updated %d titles so far", updated)

        await session.commit()

    await engine.dispose()
    logger.info("Re-clean complete: %d of %d titles updated", updated, len(rows))


REEMBED_CHECKPOINT = ".reembed_checkpoint.json"


def _load_checkpoint() -> set[str]:
    if os.path.isfile(REEMBED_CHECKPOINT):
        with open(REEMBED_CHECKPOINT) as f:
            return set(json.load(f))
    return set()


def _save_checkpoint(done_ids: set[str]) -> None:
    with open(REEMBED_CHECKPOINT, "w") as f:
        json.dump(sorted(done_ids), f)


async def reembed_catalog(resume: bool = True):
    """Re-embed all catalog items using Grounding DINO crop + FashionCLIP.

    Loads each item's saved image from disk, detects the primary clothing item,
    crops it, and updates the image_embedding in the database.

    When *resume* is True, previously completed item IDs are read from a local
    checkpoint file and skipped so the run can be stopped and restarted safely.
    """
    done_ids = _load_checkpoint() if resume else set()
    if done_ids:
        logger.info("Resuming — %d items already processed, will skip them", len(done_ids))

    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        result = await session.execute(
            text("SELECT id, image_path, product_name FROM catalog_items")
        )
        rows = result.fetchall()
        logger.info("Re-embedding %d catalog items with crop-then-embed", len(rows))

        updated = 0
        skipped = 0
        failed = 0

        for i, (row_id, image_path, product_name) in enumerate(rows):
            if str(row_id) in done_ids:
                skipped += 1
                continue

            if not image_path or not os.path.isfile(image_path):
                skipped += 1
                if (i + 1) % 500 == 0:
                    logger.info(
                        "[%d/%d] progress — updated=%d, skipped=%d, failed=%d",
                        i + 1, len(rows), updated, skipped, failed,
                    )
                continue

            try:
                with open(image_path, "rb") as f:
                    image_bytes = f.read()

                embed_bytes = crop_primary_item(image_bytes)
                image_emb = embed_image(embed_bytes)

                if not image_emb or any(math.isnan(v) for v in image_emb):
                    logger.warning("NaN embedding for %s, skipping", product_name)
                    failed += 1
                    continue

                await session.execute(
                    text(
                        "UPDATE catalog_items SET image_embedding = CAST(:emb AS vector) WHERE id = :id"
                    ),
                    {"emb": str(image_emb), "id": row_id},
                )
                updated += 1
                done_ids.add(str(row_id))

            except Exception as e:
                logger.error("Failed to re-embed %s: %s", product_name, e)
                failed += 1

            if (i + 1) % 50 == 0:
                await session.commit()
                _save_checkpoint(done_ids)
                logger.info(
                    "[%d/%d] committed — updated=%d, skipped=%d, failed=%d",
                    i + 1, len(rows), updated, skipped, failed,
                )

        await session.commit()
        _save_checkpoint(done_ids)

    await engine.dispose()
    logger.info(
        "Re-embed complete: %d updated, %d skipped, %d failed out of %d total",
        updated, skipped, failed, len(rows),
    )


def main():
    parser = argparse.ArgumentParser(description="FitCheck catalog ingestion")
    parser.add_argument("--data-dir", help="Directory with scraped JSON files")
    parser.add_argument("--file", help="Single JSON file to ingest")
    parser.add_argument("--scrape", action="store_true", help="Scrape before ingesting")
    parser.add_argument(
        "--source", choices=["grailed", "ebay", "jamesveloria"], default="grailed",
        help="Data source to scrape/ingest from (default: grailed)"
    )
    parser.add_argument(
        "--brands", nargs="+", help="Brand names to scrape (e.g. Balenciaga 'Rick Owens')"
    )
    parser.add_argument(
        "--max-listings", type=int, default=200, help="Max listings per brand (Grailed)"
    )
    parser.add_argument(
        "--delay", type=float, default=0.5, help="Delay between image downloads (seconds)"
    )
    parser.add_argument(
        "--pages", type=int, default=5, help="Number of pages to scrape per brand"
    )
    parser.add_argument(
        "--clothing-only", action="store_true",
        help="Only scrape clothing categories (tops, bottoms, outerwear — no footwear)"
    )
    parser.add_argument(
        "--reclean", action="store_true",
        help="Re-apply title cleaning to all existing catalog items (no re-embedding)"
    )
    parser.add_argument(
        "--reembed", action="store_true",
        help="Re-embed all catalog items using Grounding DINO crop + FashionCLIP"
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Ignore checkpoint and re-embed everything from scratch"
    )
    parser.add_argument(
        "--rescore", action="store_true",
        help="Backfill data_quality_score for all existing catalog items"
    )
    parser.add_argument(
        "--deduplicate", action="store_true",
        help="Run catalog deduplication (group similar items by product_group_id)"
    )
    parser.add_argument(
        "--dedup-threshold", type=float, default=0.92,
        help="Cosine similarity threshold for visual dedup grouping (default: 0.92)"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.deduplicate:
        from app.ingestion.dedup import run_dedup
        asyncio.run(run_dedup(threshold=args.dedup_threshold))
        return

    if args.rescore:
        asyncio.run(rescore_catalog())
        return

    if args.reembed:
        asyncio.run(reembed_catalog(resume=not args.no_resume))
        return

    if args.reclean:
        asyncio.run(reclean_titles())
        return

    if args.source == "jamesveloria":
        asyncio.run(
            run_jv_ingestion(
                data_dir=args.data_dir,
                scrape_first=args.scrape,
                brands=args.brands,
                delay=args.delay,
            )
        )
    elif args.source == "ebay":
        asyncio.run(
            run_ebay_ingestion(
                data_dir=args.data_dir,
                scrape_first=args.scrape,
                brands=args.brands,
                max_pages=args.pages,
                delay=args.delay,
            )
        )
    else:
        asyncio.run(
            run_ingestion(
                data_dir=args.data_dir,
                file_path=args.file,
                scrape_first=args.scrape,
                brands=args.brands,
                max_listings=args.max_listings,
                pages=args.pages,
                delay=args.delay,
                clothing_only=args.clothing_only,
            )
        )


if __name__ == "__main__":
    main()
