"""
Data quality score computation for catalog items.

Computes a 0.0–1.0 score based on metadata completeness. Higher scores
indicate better-identified items that should be slightly favored in matching.
"""

import re

from app.ingestion.scraper import TIER_1_BRANDS, extract_season

_BRAND_SET = {b.lower() for b in TIER_1_BRANDS}

WEIGHT_BRAND = 0.20
WEIGHT_PRODUCT_NAME = 0.25
WEIGHT_SEASON = 0.20
WEIGHT_IMAGE = 0.20
WEIGHT_CATEGORY = 0.15


def _brand_score(brand: str) -> float:
    """1.0 if brand matches a known brand exactly."""
    if not brand:
        return 0.0
    return 1.0 if brand.lower() in _BRAND_SET else 0.5


def _product_name_score(product_name: str, brand: str) -> float:
    """Score based on product name quality."""
    if not product_name:
        return 0.0

    cleaned = product_name.lower()
    brand_lower = brand.lower()
    cleaned = re.sub(re.escape(brand_lower), "", cleaned).strip()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    words = [w for w in cleaned.split() if len(w) > 1]

    if len(words) < 2:
        return 0.2

    generic_only = {"jacket", "coat", "shirt", "pants", "shoes", "hoodie",
                    "sweater", "shorts", "boots", "sneakers", "top", "bottom"}
    if all(w in generic_only for w in words):
        return 0.4

    if len(words) >= 3:
        return 1.0

    return 0.7


def _season_score(season: str, title: str = "") -> float:
    """1.0 if a valid season/year is present."""
    if season and re.search(r"(SS|FW|Pre-Fall|Resort)\s*\d{4}", season):
        return 1.0

    if season:
        return 0.7

    extracted = extract_season(title) if title else ""
    if extracted:
        return 0.8

    return 0.0


def _image_score(has_embedding: bool, image_path: str | None = None) -> float:
    """1.0 if image embedding was successfully generated (implies good image)."""
    if has_embedding:
        return 1.0
    if image_path:
        return 0.3
    return 0.0


def _category_score(category: str) -> float:
    """Score based on category specificity."""
    if not category:
        return 0.0

    if "." in category:
        return 1.0

    broad_cats = {"clothing", "outerwear", "tops", "bottoms", "footwear", "accessories"}
    if category.lower() in broad_cats:
        return 0.5

    return 0.7


def compute_quality_score(
    brand: str,
    product_name: str,
    season: str,
    category: str,
    has_image_embedding: bool,
    image_path: str | None = None,
    title: str = "",
) -> float:
    """Compute the overall data quality score (0.0 to 1.0)."""
    score = (
        WEIGHT_BRAND * _brand_score(brand)
        + WEIGHT_PRODUCT_NAME * _product_name_score(product_name, brand)
        + WEIGHT_SEASON * _season_score(season, title)
        + WEIGHT_IMAGE * _image_score(has_image_embedding, image_path)
        + WEIGHT_CATEGORY * _category_score(category)
    )
    return round(min(1.0, max(0.0, score)), 4)
