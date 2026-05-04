"""
Strict quality filtering for eBay listings before catalog ingestion.

Applies multiple gates to ensure only high-quality, well-identified items
make it into the catalog. Returns True if the listing passes all checks.
"""

import logging
import re

from app.ingestion.scraper import extract_season, TIER_1_BRANDS

logger = logging.getLogger(__name__)

_BRAND_LOOKUP = {b.lower(): b for b in TIER_1_BRANDS}

GENERIC_TITLES = re.compile(
    r"^(men'?s?|women'?s?|unisex)?\s*"
    r"(new|used|vintage)?\s*"
    r"(designer|luxury|authentic)?\s*"
    r"(jacket|coat|shirt|pants|shorts|sweater|hoodie|shoes|sneakers|boots|top|bottom)s?\s*$",
    re.IGNORECASE,
)

MIN_TITLE_WORDS = 3

MIN_IMAGE_DIMENSION = 400

VALID_CATEGORY_KEYWORDS = [
    "jacket", "coat", "vest", "shirt", "pants", "jeans", "shorts",
    "sweater", "hoodie", "sweatshirt", "sneakers", "boots", "shoes",
    "loafers", "polo", "blazer", "parka", "bomber", "cardigan",
    "tee", "t-shirt", "denim", "trousers", "joggers", "clothing",
    "outerwear", "tops", "bottoms", "footwear", "knitwear",
]


def _normalize_brand(brand: str) -> str:
    return brand.lower().strip()


def verify_brand(listing_brand: str, searched_brand: str) -> bool:
    """Check that the listing's brand matches the searched brand using word boundaries."""
    listing_norm = _normalize_brand(listing_brand)
    searched_norm = _normalize_brand(searched_brand)

    if listing_norm == searched_norm:
        return True

    pattern = r"(?:^|[\s,/&-])" + re.escape(searched_norm) + r"(?:$|[\s,/&-])"
    if re.search(pattern, listing_norm):
        return True

    if len(searched_norm) > 4:
        if listing_norm in searched_norm:
            return True

    searched_parts = searched_norm.split()
    if len(searched_parts) > 1:
        if all(re.search(r"\b" + re.escape(part) + r"\b", listing_norm) for part in searched_parts):
            return True

    return False


NON_CLOTHING_KEYWORDS = re.compile(
    r"\b(barbie|doll|mattel|toy|figurine|action figure|plush|stuffed|"
    r"perfume|cologne|fragrance|eau de|parfum|"
    r"phone case|iphone|samsung|wallet|keychain|"
    r"candle|mug|plate|pillow|blanket|towel|"
    r"infant|baby|toddler|newborn|preemie|months?\b.*\b(?:boys?|girls?)|"
    r"pet|dog|cat)\b",
    re.IGNORECASE,
)


def check_product_name_quality(title: str, brand: str) -> bool:
    """Ensure the title has real product information, not just generic terms."""
    cleaned = title.strip()

    if NON_CLOTHING_KEYWORDS.search(cleaned):
        return False

    brand_lower = brand.lower()
    cleaned_for_check = re.sub(re.escape(brand_lower), "", cleaned.lower()).strip()
    cleaned_for_check = re.sub(r"[^\w\s]", " ", cleaned_for_check)
    cleaned_for_check = re.sub(r"\s+", " ", cleaned_for_check).strip()

    if GENERIC_TITLES.match(cleaned_for_check):
        return False

    meaningful_words = [
        w for w in cleaned_for_check.split()
        if len(w) > 1 and w.lower() not in (
            "new", "used", "men", "mens", "women", "womens", "unisex",
            "size", "the", "and", "for", "with", "from", "a", "an",
        )
    ]

    return len(meaningful_words) >= MIN_TITLE_WORDS


def check_season(listing: dict) -> str:
    """Try to extract a season from item specifics or the title. Returns the season string or empty."""
    season = listing.get("season", "")
    if season:
        normalized = _normalize_season_specific(season)
        if normalized:
            return normalized

    title_season = extract_season(listing.get("title", ""))
    if title_season:
        return title_season

    specifics = listing.get("item_specifics", {})
    style = specifics.get("style", "")
    if style:
        title_season = extract_season(style)
        if title_season:
            return title_season

    return ""


def _normalize_season_specific(season_str: str) -> str:
    """Normalize eBay's season item specific to our format."""
    s = season_str.strip()
    if not s:
        return ""

    season_from_title = extract_season(s)
    if season_from_title:
        return season_from_title

    season_map = {
        "spring": "SS",
        "summer": "SS",
        "fall": "FW",
        "autumn": "FW",
        "winter": "FW",
    }
    for keyword, prefix in season_map.items():
        if keyword in s.lower():
            year_match = re.search(r"\b(20\d{2})\b", s)
            if year_match:
                return f"{prefix}{year_match.group(1)}"
            return ""

    return ""


def check_image_quality(listing: dict) -> bool:
    """Verify image meets minimum quality standards."""
    image_url = listing.get("image_url", "")
    if not image_url:
        return False

    stock_indicators = ["stock-photo", "placeholder", "no-image", "noimage"]
    url_lower = image_url.lower()
    if any(ind in url_lower for ind in stock_indicators):
        return False

    img_w = listing.get("image_width", 0)
    img_h = listing.get("image_height", 0)
    if img_w and img_h:
        if img_w < MIN_IMAGE_DIMENSION or img_h < MIN_IMAGE_DIMENSION:
            return False

    return True


def check_category(listing: dict) -> bool:
    """Validate that the listing has a recognizable clothing category."""
    category = listing.get("category", "").lower()
    if not category:
        return False

    return any(kw in category for kw in VALID_CATEGORY_KEYWORDS)


def filter_listing(listing: dict, searched_brand: str) -> tuple[bool, str]:
    """Apply all quality gates to an eBay listing.

    Returns (passed, reason) where reason explains rejection.
    """
    brand = listing.get("brand", "")
    if not brand:
        return False, "no_brand"

    if not verify_brand(brand, searched_brand):
        return False, "brand_mismatch"

    title = listing.get("title", "")
    if not check_product_name_quality(title, brand):
        return False, "generic_title"

    if not check_image_quality(listing):
        return False, "bad_image"

    return True, "passed"


def filter_listings(
    listings: list[dict], searched_brand: str
) -> tuple[list[dict], dict[str, int]]:
    """Filter a batch of listings, returning those that pass and rejection stats."""
    passed: list[dict] = []
    stats: dict[str, int] = {"total": len(listings), "passed": 0}

    for listing in listings:
        ok, reason = filter_listing(listing, searched_brand)
        if ok:
            season = check_season(listing)
            if season:
                listing["season"] = season
            passed.append(listing)
            stats["passed"] = stats.get("passed", 0) + 1
        else:
            stats[reason] = stats.get(reason, 0) + 1

    logger.info(
        "Quality filter: %d/%d passed | %s",
        len(passed), len(listings),
        " | ".join(f"{k}={v}" for k, v in stats.items() if k not in ("total", "passed")),
    )
    return passed, stats
