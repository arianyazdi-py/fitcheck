"""
eBay Browse API client with OAuth2 client_credentials token flow.

Uses EBAY_APP_ID and EBAY_CERT_ID from the environment to obtain a
short-lived access token, cached in memory with a 5-minute safety buffer.
"""

import asyncio
import base64
import logging
import os
import re
import time

import httpx

logger = logging.getLogger(__name__)

EBAY_APP_ID = os.getenv("EBAY_APP_ID", "")
EBAY_CERT_ID = os.getenv("EBAY_CERT_ID", "")

_SANDBOX = "SBX" in os.getenv("EBAY_APP_ID", "").upper()
_BASE = "https://api.sandbox.ebay.com" if _SANDBOX else "https://api.ebay.com"
TOKEN_URL = f"{_BASE}/identity/v1/oauth2/token"
BROWSE_URL = f"{_BASE}/buy/browse/v1/item_summary/search"
SCOPE = "https://api.ebay.com/oauth/api_scope"

TOKEN_BUFFER_SECONDS = 300

_cached_token: str | None = None
_token_expires_at: float = 0.0
_token_lock = asyncio.Lock()

_shared_client: httpx.AsyncClient | None = None


def _get_shared_client() -> httpx.AsyncClient:
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        _shared_client = httpx.AsyncClient(timeout=15.0)
    return _shared_client


async def _get_access_token() -> str:
    """Obtain or return a cached OAuth2 client_credentials token."""
    global _cached_token, _token_expires_at

    if _cached_token and time.time() < _token_expires_at:
        return _cached_token

    async with _token_lock:
        if _cached_token and time.time() < _token_expires_at:
            return _cached_token

        if not EBAY_APP_ID or not EBAY_CERT_ID:
            raise RuntimeError("EBAY_APP_ID and EBAY_CERT_ID must be set in .env")

        credentials = base64.b64encode(f"{EBAY_APP_ID}:{EBAY_CERT_ID}".encode()).decode()
        client = _get_shared_client()

        resp = await client.post(
            TOKEN_URL,
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={
                "grant_type": "client_credentials",
                "scope": SCOPE,
            },
        )
        resp.raise_for_status()
        data = resp.json()

        _cached_token = data["access_token"]
        expires_in = data.get("expires_in", 7200)
        _token_expires_at = time.time() + expires_in - TOKEN_BUFFER_SECONDS

        logger.info("eBay OAuth token acquired, expires in %ds", expires_in)
        return _cached_token


CATEGORY_MAP = {
    "jacket": "3002",
    "coat": "3002",
    "blazer": "3002",
    "outerwear": "3002",
    "t-shirt": "15687",
    "tee": "15687",
    "shirt": "57990",
    "tops": "15687",
    "hoodie": "155183",
    "sweater": "11484",
    "sweatshirt": "155183",
    "jeans": "11483",
    "pants": "57989",
    "trousers": "57989",
    "shorts": "15689",
    "bottoms": "57989",
    "sneakers": "93427",
    "boots": "11498",
    "shoes": "93427",
    "footwear": "93427",
}


def _build_query(item: dict) -> str:
    parts = []
    brand = item.get("brand", "")
    if brand and brand.lower() != "unknown":
        parts.append(brand)
    if item.get("color"):
        parts.append(item["color"])
    if item.get("material"):
        parts.append(item["material"])
    if item.get("style"):
        parts.append(item["style"])
    if item.get("pattern") and item["pattern"].lower() != "solid":
        parts.append(item["pattern"])
    parts.append(item.get("category", ""))

    details = item.get("details", [])
    if details:
        parts.extend(details[:2])

    return " ".join(p for p in parts if p).strip()


_QUERY_NOISE = re.compile(
    r"[^\x20-\x7E]"       # non-ASCII (emoji, flags, smart quotes)
    r"|\([^)]*\)"          # parenthetical junk like (.5)
    r"|\b(sz|size)\.?\s*\w+\b",  # size refs
    re.IGNORECASE,
)


def _clean_query(query: str) -> str:
    """Strip emoji, parentheticals, and other noise from eBay queries."""
    cleaned = _QUERY_NOISE.sub(" ", query)
    return re.sub(r"\s+", " ", cleaned).strip()


def _ebay_category_id(category: str) -> str | None:
    cat = category.lower().strip()
    if not cat:
        return None
    if cat in CATEGORY_MAP:
        return CATEGORY_MAP[cat]
    for key, cid in CATEGORY_MAP.items():
        if key in cat or cat in key:
            return cid
    return None


async def search_ebay(item: dict) -> dict:
    """Search eBay Browse API for listings matching the clothing item.

    Builds a keyword query from item attributes, applies category filtering,
    and returns results in the same format as the Grailed search service.
    """
    query = _clean_query(_build_query(item))
    if not query:
        return {"query_used": "", "results": []}

    category = item.get("category", "")
    category_id = _ebay_category_id(category)

    params: dict[str, str] = {
        "q": query,
        "limit": "20",
        "filter": "conditionIds:{3000}",
    }
    if category_id:
        params["category_ids"] = category_id

    client = _get_shared_client()
    token = await _get_access_token()

    logger.info("eBay search (%s): query=%r, category_id=%s",
                 "sandbox" if _SANDBOX else "production", query, category_id)
    resp = await client.get(
        BROWSE_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
        },
        params=params,
    )
    resp.raise_for_status()
    data = resp.json()

    summaries = data.get("itemSummaries", [])
    logger.info("eBay returned %d results for query=%r", len(summaries), query)

    results = []
    for s in summaries:
        price_obj = s.get("price", {})
        image_obj = s.get("image", {})
        condition = s.get("condition", "Pre-Owned")

        results.append({
            "title": s.get("title", ""),
            "price": price_obj.get("value", "0.00"),
            "currency": price_obj.get("currency", "USD"),
            "condition": condition,
            "image_url": image_obj.get("imageUrl", ""),
            "listing_url": s.get("itemWebUrl", ""),
        })

    return {"query_used": query, "results": results}
