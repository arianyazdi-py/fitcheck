"""
Grailed scraper — fetches sold listings from Grailed for designer brands.

Uses the grailed_api package (no API key needed) to pull product data
including titles, images, categories, and prices.
"""

import json
import logging
import re
import time
from pathlib import Path

from grailed_api import GrailedAPIClient
from grailed_api.enums.categories import Tops, Bottoms, Outerwear, Footwear

logger = logging.getLogger(__name__)

TIER_1_BRANDS = [
    # Original
    "Balenciaga",
    "Rick Owens",
    "Louis Vuitton",
    "Gucci",
    "Prada",
    "Maison Margiela",
    "Saint Laurent Paris",
    "Dior",
    "Chrome Hearts",
    "The North Face",
    "Nike",
    "Supreme",
    # Luxury
    "Bottega Veneta",
    "Celine",
    "Givenchy",
    "Valentino",
    "Versace",
    # Streetwear
    "Stussy",
    "Palace",
    "Off-White",
    "Bape",
    # Contemporary
    "Acne Studios",
    "Lemaire",
    "Our Legacy",
    "AMI",
    # Mainstream
    "Carhartt WIP",
    "Arc'teryx",
]

ALL_CATEGORIES = [
    Outerwear.BOMBERS,
    Outerwear.DENIM_JACKETS,
    Outerwear.HEAVY_COATS,
    Outerwear.LEATHER_JACKETS,
    Outerwear.LIGHT_JACKETS,
    Outerwear.PARKAS,
    Outerwear.VESTS,
    Tops.BUTTON_UPS,
    Tops.LONG_SLEEVE_SHIRTS,
    Tops.SHORT_SLEEVE_SHIRTS,
    Tops.SWEATERS_KNITWEAR,
    Tops.SWEATSHIRTS,
    Bottoms.CASUAL_PANTS,
    Bottoms.DENIM,
    Bottoms.SHORTS,
    Footwear.BOOTS,
    Footwear.HITOP_SNEAKERS,
    Footwear.LOWTOP_SNEAKERS,
    Footwear.LEATHER,
]

SEASON_PATTERNS = [
    (r'\b(SS|Spring[/ ]?Summer)\s*[\'"]?(\d{2,4})\b', lambda m: f"SS{_normalize_year(m.group(2))}"),
    (r'\b(FW|Fall[/ ]?Winter|Autumn[/ ]?Winter)\s*[\'"]?(\d{2,4})\b', lambda m: f"FW{_normalize_year(m.group(2))}"),
    (r'\b(Pre[- ]?Fall)\s*[\'"]?(\d{2,4})\b', lambda m: f"Pre-Fall {_normalize_year(m.group(2))}"),
    (r'\b(Resort|Cruise)\s*[\'"]?(\d{2,4})\b', lambda m: f"Resort {_normalize_year(m.group(2))}"),
    (r'\b(Spring)\s*[\'"]?(\d{2,4})\b', lambda m: f"SS{_normalize_year(m.group(2))}"),
    (r'\b(Fall)\s*[\'"]?(\d{2,4})\b', lambda m: f"FW{_normalize_year(m.group(2))}"),
    (r'\b(Winter)\s*[\'"]?(\d{2,4})\b', lambda m: f"FW{_normalize_year(m.group(2))}"),
    (r'\b(Summer)\s*[\'"]?(\d{2,4})\b', lambda m: f"SS{_normalize_year(m.group(2))}"),
]


def _normalize_year(year_str: str) -> str:
    if len(year_str) == 2:
        return f"20{year_str}"
    return year_str


def extract_season(title: str) -> str:
    """Try to extract season/year from a listing title."""
    for pattern, formatter in SEASON_PATTERNS:
        match = re.search(pattern, title, re.IGNORECASE)
        if match:
            return formatter(match)
    return ""


def _get_image_url(product: dict) -> str | None:
    """Extract the best image URL from a Grailed product."""
    cover = product.get("cover_photo")
    if cover and cover.get("url"):
        return cover["url"]
    return None


CLOTHING_CATEGORIES = [
    Outerwear.BOMBERS,
    Outerwear.DENIM_JACKETS,
    Outerwear.HEAVY_COATS,
    Outerwear.LEATHER_JACKETS,
    Outerwear.LIGHT_JACKETS,
    Outerwear.PARKAS,
    Outerwear.VESTS,
    Tops.BUTTON_UPS,
    Tops.LONG_SLEEVE_SHIRTS,
    Tops.SHORT_SLEEVE_SHIRTS,
    Tops.SWEATERS_KNITWEAR,
    Tops.SWEATSHIRTS,
    Bottoms.CASUAL_PANTS,
    Bottoms.DENIM,
    Bottoms.SHORTS,
]


def scrape_brand(
    brand_name: str,
    max_listings: int = 200,
    pages: int = 5,
    delay: float = 1.0,
    categories: list | None = None,
) -> list[dict]:
    """Fetch sold listings for a brand from Grailed.

    Returns list of dicts with brand, title, season, category, image_url, price, grailed_id.
    """
    client = GrailedAPIClient()
    all_listings = []
    seen_ids = set()

    hits_per_page = min(40, max_listings)

    kwargs: dict = {
        "sold": True,
        "on_sale": False,
        "designers": [brand_name],
        "hits_per_page": hits_per_page,
    }
    if categories:
        kwargs["categories"] = categories

    for page in range(1, pages + 1):
        if len(all_listings) >= max_listings:
            break

        try:
            products = client.find_products(
                **kwargs,
                page=page,
            )
        except Exception as e:
            logger.error("Grailed API error for %s page %d: %s", brand_name, page, e)
            break

        if not products:
            logger.info("No more results for %s at page %d", brand_name, page)
            break

        for p in products:
            pid = p.get("id")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            image_url = _get_image_url(p)
            if not image_url:
                continue

            title = p.get("title", "").strip()
            if not title:
                continue

            season = extract_season(title)
            category = p.get("category_path", p.get("category", ""))

            all_listings.append({
                "brand": brand_name,
                "title": title,
                "season": season,
                "category": category,
                "image_url": image_url,
                "price": p.get("sold_price") or p.get("price"),
                "color": p.get("color", ""),
                "size": p.get("size", ""),
                "condition": p.get("condition", ""),
                "grailed_id": pid,
            })

        logger.info(
            "Page %d: got %d listings for %s (total: %d)",
            page, len(products), brand_name, len(all_listings),
        )

        if page < pages:
            time.sleep(delay)

    logger.info("Scraped %d listings for %s", len(all_listings), brand_name)
    return all_listings[:max_listings]


def scrape_all_brands(
    output_dir: str = "scraped_data",
    brands: list[str] | None = None,
    max_listings: int = 200,
    pages: int = 5,
    delay: float = 1.5,
    categories: list | None = None,
) -> dict[str, int]:
    """Scrape all target brands. Returns dict of brand -> listing count."""
    target_brands = brands or TIER_1_BRANDS
    results = {}
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for brand in target_brands:
        listings = scrape_brand(brand, max_listings=max_listings, pages=pages, delay=delay, categories=categories)
        results[brand] = len(listings)

        slug = brand.lower().replace(" ", "-")
        file_path = out_path / f"{slug}.json"
        with open(file_path, "w") as f:
            json.dump(listings, f, indent=2)
        logger.info("Saved %d listings for %s to %s", len(listings), brand, file_path)

        time.sleep(delay)

    total = sum(results.values())
    logger.info("Scraping complete: %d brands, %d total listings", len(results), total)
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    scrape_all_brands()
