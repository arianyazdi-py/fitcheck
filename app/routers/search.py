import asyncio
import logging
import re as _re

from fastapi import APIRouter, HTTPException

from app.models.schemas import SearchRequest, SearchResponse
from app.services.ebay_service import search_ebay
from app.services.grailed_search_service import search_grailed

logger = logging.getLogger(__name__)
router = APIRouter()


async def _search_all(item_dict: dict) -> dict:
    """Search Grailed and eBay concurrently, merge results."""
    grailed_task = asyncio.create_task(_safe_search("Grailed", search_grailed, item_dict))
    ebay_task = asyncio.create_task(_safe_search("eBay", search_ebay, item_dict))

    grailed_result, ebay_result = await asyncio.gather(grailed_task, ebay_task)

    combined_results = ebay_result.get("results", []) + grailed_result.get("results", [])
    query = grailed_result.get("query_used") or ebay_result.get("query_used", "")

    logger.info(
        "Combined search: %d Grailed + %d eBay = %d total",
        len(grailed_result.get("results", [])),
        len(ebay_result.get("results", [])),
        len(combined_results),
    )
    return {"query_used": query, "results": combined_results}


async def _safe_search(name: str, fn, item_dict: dict) -> dict:
    try:
        return await fn(item_dict)
    except Exception as e:
        logger.error("%s search failed: %s", name, e)
        return {"query_used": "", "results": []}


@router.post("/search", response_model=SearchResponse)
async def search_items(item: SearchRequest):
    logger.info("POST /search — category=%s, color=%s, style=%s", item.category, item.color, item.style)

    try:
        result = await _search_all(item.model_dump())
        logger.info("Search complete: query=%r, %d results", result.get("query_used", ""), len(result.get("results", [])))
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

    return result


_NOISE_PATTERNS = _re.compile(
    r"""
    \b(SS|FW|AW|Pre-Fall|Resort)\s*'?\d{2,4}\b  # season codes
    | \b\d{4}\b                                    # standalone years
    | \*[^*]+\*                                    # *RARE*, *GRAIL*, etc.
    | \b(sz|size)\.?\s*\w+\b                       # size refs
    | \b(fits?\s+(big|small|oversized|tts))\b      # fit notes
    | [‼️🔥💥🐝]+                                   # emoji spam
    | \bNEW\b|\bRAR[E]?\b|\bGRAIL\b               # hype words
    """,
    _re.IGNORECASE | _re.VERBOSE,
)


def _simplify_product_name(name: str) -> str:
    """Strip season codes, sizes, emoji, and hype words from product names."""
    cleaned = _NOISE_PATTERNS.sub(" ", name)
    cleaned = _re.sub(r"\s+", " ", cleaned).strip(" -–—/")
    return cleaned


@router.post("/search/multi", response_model=SearchResponse)
async def search_multi(item: SearchRequest):
    logger.info("POST /search/multi — category=%s, brand=%s", item.category, item.brand)

    details = item.details or []
    raw_product_name = " ".join(details[:2]) if details else item.category
    product_name = _simplify_product_name(raw_product_name)

    simplified_item = item.model_dump()
    simplified_item["details"] = [product_name] if product_name else []

    result = await _search_all(simplified_item)
    return result
