"""
Grailed search service — searches active Grailed listings for secondhand items.
"""

import logging

from grailed_api import GrailedAPIClient

logger = logging.getLogger(__name__)

_client: GrailedAPIClient | None = None


def _get_client() -> GrailedAPIClient:
    global _client
    if _client is None:
        _client = GrailedAPIClient()
    return _client


def _build_query(item: dict, include_brand: bool = True) -> str:
    parts = []
    if include_brand and item.get("brand") and item["brand"].lower() != "unknown":
        parts.append(item["brand"])
    if item.get("color"):
        parts.append(item["color"])
    if item.get("material"):
        parts.append(item["material"])
    if item.get("style"):
        parts.append(item["style"])
    if item.get("pattern") and item["pattern"].lower() != "solid":
        parts.append(item["pattern"])
    parts.append(item.get("category", ""))

    detail_terms = item.get("details", [])
    if detail_terms:
        parts.extend(detail_terms)

    return " ".join(p for p in parts if p).strip()


def _get_image_url(product: dict) -> str:
    cover = product.get("cover_photo", {})
    if cover:
        url = cover.get("url", "")
        if url:
            return url
    return ""


CONDITION_LABELS = {
    "is_new": "New",
    "is_gently_used": "Gently Used",
    "is_used": "Used",
    "is_worn": "Well Worn",
    "is_not_specified": "Not Specified",
}


def _get_listing_url(product: dict) -> str:
    pid = product.get("id", "")
    if pid:
        return f"https://www.grailed.com/listings/{pid}"
    return ""


def _search_once(client: GrailedAPIClient, query: str, designers: list[str]) -> list:
    try:
        return client.find_products(
            sold=False,
            on_sale=True,
            query_search=query,
            designers=designers,
            hits_per_page=20,
            page=1,
        )
    except Exception as e:
        logger.error("Grailed search failed: %s", e)
        return []


def _build_attempts(item: dict) -> list[str]:
    """Build progressively simpler queries for relaxation."""
    color = item.get("color", "")
    material = item.get("material", "")
    style = item.get("style", "")
    category = item.get("category", "")
    details = list(item.get("details", []))

    attempts = []

    # Attempt 1: core attributes + first 2 details
    parts = [p for p in [color, material, style, category] if p]
    if details:
        parts.extend(details[:2])
    if parts:
        attempts.append(" ".join(parts))

    # Attempt 2: first detail only (product name) — shortened to 4 words max
    if details:
        words = details[0].split()
        if len(words) > 4:
            short = " ".join(words[:4])
            if short not in attempts:
                attempts.append(short)
        if len(words) > 2:
            shorter = " ".join(words[:2])
            if shorter not in attempts:
                attempts.append(shorter)

    # Attempt 3: core attributes only
    core = [p for p in [color, material, style, category] if p]
    core_q = " ".join(core)
    if core_q and core_q not in attempts:
        attempts.append(core_q)

    # Attempt 4: color + category
    simple = [p for p in [color, category] if p]
    simple_q = " ".join(simple)
    if simple_q and simple_q not in attempts:
        attempts.append(simple_q)

    # Attempt 5: just category
    if category and category not in attempts:
        attempts.append(category)

    return attempts


async def search_grailed(item: dict) -> dict:
    """Search Grailed with progressive query relaxation."""
    client = _get_client()

    designers: list[str] = []
    brand = item.get("brand", "")
    has_brand = brand and brand.lower() != "unknown"
    if has_brand:
        designers = [brand]

    attempts = _build_attempts(item)
    if not attempts and not designers:
        return {"query_used": "", "results": []}

    if not attempts:
        attempts = [""]

    best_products: list = []
    best_query = ""
    min_acceptable = 3

    for i, query in enumerate(attempts, 1):
        label = f"{brand} {query}".strip() if has_brand else query
        logger.info("Grailed search attempt %d/%d: query=%r, designers=%s",
                     i, len(attempts), query, designers or "any")

        products = _search_once(client, query, designers)
        logger.info("Grailed attempt %d returned %d results", i, len(products))

        if len(products) >= min_acceptable:
            best_products = products
            best_query = label
            break

        if len(products) > len(best_products):
            best_products = products
            best_query = label

    results = []
    for p in best_products[:20]:
        price = p.get("price", 0)
        price_str = f"{price}" if price else "0.00"
        raw_condition = p.get("condition", "")
        condition = CONDITION_LABELS.get(raw_condition, raw_condition or "Used")

        results.append({
            "title": p.get("title", "") or p.get("designer_names", ""),
            "price": price_str,
            "currency": "USD",
            "condition": condition,
            "image_url": _get_image_url(p),
            "listing_url": _get_listing_url(p),
        })

    logger.info("Grailed final: %d results for query=%r", len(results), best_query)
    return {"query_used": best_query, "results": results}
