"""
eBay Browse API scraper — fetches active listings for designer brands.

Uses the same OAuth2 client_credentials flow as ebay_service.py. Iterates
over TIER_1_BRANDS, searches each brand across clothing categories, applies
API-level quality filters, then saves structured results to JSON.
"""

import asyncio
import base64
import json
import logging
import os
import re
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

EBAY_APP_ID = os.getenv("EBAY_APP_ID", "")
EBAY_CERT_ID = os.getenv("EBAY_CERT_ID", "")

_SANDBOX = "SBX" in EBAY_APP_ID.upper()
_BASE = "https://api.sandbox.ebay.com" if _SANDBOX else "https://api.ebay.com"
TOKEN_URL = f"{_BASE}/identity/v1/oauth2/token"
BROWSE_URL = f"{_BASE}/buy/browse/v1/item_summary/search"
SCOPE = "https://api.ebay.com/oauth/api_scope"

TOKEN_BUFFER_SECONDS = 300

_cached_token: str | None = None
_token_expires_at: float = 0.0
_token_lock = asyncio.Lock()

EBAY_CATEGORY_IDS = {
    "outerwear": "3002",
    "shirts": "185100",
    "pants": "57989",
    "shorts": "15689",
    "sweaters": "63850",
    "hoodies": "155183",
    "shoes": "15709",
}

CONDITION_IDS = "1000|1500|2000|2500"


async def _get_access_token(client: httpx.AsyncClient) -> str:
    global _cached_token, _token_expires_at

    if _cached_token and time.time() < _token_expires_at:
        return _cached_token

    async with _token_lock:
        if _cached_token and time.time() < _token_expires_at:
            return _cached_token

        if not EBAY_APP_ID or not EBAY_CERT_ID:
            raise RuntimeError("EBAY_APP_ID and EBAY_CERT_ID must be set in .env")

        credentials = base64.b64encode(
            f"{EBAY_APP_ID}:{EBAY_CERT_ID}".encode()
        ).decode()

        resp = await client.post(
            TOKEN_URL,
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"grant_type": "client_credentials", "scope": SCOPE},
        )
        resp.raise_for_status()
        data = resp.json()

        _cached_token = data["access_token"]
        expires_in = data.get("expires_in", 7200)
        _token_expires_at = time.time() + expires_in - TOKEN_BUFFER_SECONDS

        logger.info("eBay OAuth token acquired, expires in %ds", expires_in)
        return _cached_token


def _extract_item_specifics(item: dict) -> dict[str, str]:
    """Pull key item specifics from the localizedAspects array."""
    specifics: dict[str, str] = {}
    for aspect in item.get("localizedAspects", []):
        name = aspect.get("name", "").lower()
        value = aspect.get("value", "")
        if name in ("brand", "season", "style", "model", "mpn", "type", "department"):
            specifics[name] = value
    return specifics


def _extract_image_url(item: dict) -> str | None:
    image = item.get("image", {})
    url = image.get("imageUrl", "")
    if not url:
        thumbnailImages = item.get("thumbnailImages", [])
        if thumbnailImages:
            url = thumbnailImages[0].get("imageUrl", "")
    return url or None


def _extract_image_dimensions(item: dict) -> tuple[int, int]:
    image = item.get("image", {})
    w = image.get("width", 0)
    h = image.get("height", 0)
    return (int(w) if w else 0, int(h) if h else 0)


def _parse_listing(item: dict, searched_brand: str) -> dict | None:
    """Parse an eBay Browse API item summary into our internal format."""
    title = item.get("title", "")
    if not title:
        return None

    image_url = _extract_image_url(item)
    if not image_url:
        return None

    specifics = _extract_item_specifics(item)

    brand = specifics.get("brand", searched_brand)
    season = specifics.get("season", "")
    model = specifics.get("model", "") or specifics.get("mpn", "")

    category_path = ""
    categories = item.get("categories", [])
    if categories:
        category_path = categories[-1].get("categoryName", "")

    item_id = item.get("itemId", "")
    condition = item.get("condition", "")

    img_w, img_h = _extract_image_dimensions(item)

    price_obj = item.get("price", {})
    price = price_obj.get("value", "")

    return {
        "brand": brand,
        "title": title,
        "season": season,
        "model": model,
        "category": category_path,
        "image_url": image_url,
        "image_width": img_w,
        "image_height": img_h,
        "item_id": item_id,
        "condition": condition,
        "price": price,
        "item_specifics": specifics,
        "source": "ebay",
    }


async def _search_brand_category(
    client: httpx.AsyncClient,
    brand: str,
    category_id: str,
    max_pages: int = 5,
    delay: float = 1.0,
) -> list[dict]:
    """Search eBay for a brand within a category, paginating through results."""
    results: list[dict] = []
    offset = 0
    limit = 200

    for page in range(max_pages):
        token = await _get_access_token(client)

        params = {
            "q": brand,
            "category_ids": category_id,
            "filter": (
                f"conditionIds:{{{CONDITION_IDS}}},"
                "deliveryCountry:US"
            ),
            "limit": str(limit),
            "offset": str(offset),
            "fieldgroups": "EXTENDED",
        }

        try:
            resp = await client.get(
                BROWSE_URL,
                params=params,
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            logger.error(
                "eBay API error for %s (category %s, page %d): %s",
                brand, category_id, page + 1, e,
            )
            break

        data = resp.json()
        items = data.get("itemSummaries", [])

        if not items:
            break

        for item in items:
            parsed = _parse_listing(item, brand)
            if parsed:
                results.append(parsed)

        total = data.get("total", 0)
        offset += limit

        if offset >= total or offset >= 10000:
            break

        logger.info(
            "  [%s / category %s] page %d: %d items (total available: %d)",
            brand, category_id, page + 1, len(items), total,
        )

        await asyncio.sleep(delay)

    return results


async def scrape_brand(
    brand: str,
    client: httpx.AsyncClient,
    max_pages: int = 5,
    delay: float = 1.0,
) -> list[dict]:
    """Scrape all categories for a single brand."""
    all_listings: list[dict] = []
    seen_ids: set[str] = set()

    for cat_name, cat_id in EBAY_CATEGORY_IDS.items():
        logger.info("Scraping %s — %s (category %s)", brand, cat_name, cat_id)
        listings = await _search_brand_category(
            client, brand, cat_id, max_pages=max_pages, delay=delay,
        )

        for listing in listings:
            item_id = listing.get("item_id", "")
            if item_id and item_id not in seen_ids:
                seen_ids.add(item_id)
                all_listings.append(listing)

        logger.info(
            "  %s — %s: %d unique listings", brand, cat_name, len(listings),
        )

    logger.info("Total for %s: %d unique listings", brand, len(all_listings))
    return all_listings


async def scrape_all_brands(
    output_dir: str = "scraped_data/ebay",
    brands: list[str] | None = None,
    max_pages: int = 5,
    delay: float = 1.0,
) -> str:
    """Scrape eBay for all brands and save results to JSON files.

    Returns the output directory path.
    """
    from app.ingestion.scraper import TIER_1_BRANDS

    brands_to_scrape = brands or TIER_1_BRANDS
    os.makedirs(output_dir, exist_ok=True)

    async with httpx.AsyncClient(timeout=30.0) as client:
        for brand in brands_to_scrape:
            brand_slug = brand.lower().replace(" ", "_").replace("'", "")
            output_file = os.path.join(output_dir, f"{brand_slug}.json")

            if os.path.isfile(output_file):
                logger.info("Skipping %s — already scraped (%s)", brand, output_file)
                continue

            listings = await scrape_brand(
                brand, client, max_pages=max_pages, delay=delay,
            )

            with open(output_file, "w") as f:
                json.dump(listings, f, indent=2)

            logger.info("Saved %d listings for %s → %s", len(listings), brand, output_file)
            await asyncio.sleep(2.0)

    logger.info("eBay scrape complete. Output: %s", output_dir)
    return output_dir
