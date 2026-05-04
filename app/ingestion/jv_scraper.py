"""
James Veloria sold archive scraper.

Scrapes product listings from jamesveloria.com sold archive pages.
Each designer has their own page (sometimes paginated as pt-2, pt-3, etc).

Usage:
    python -m app.ingestion.jv_scraper [--output-dir scraped_data/jamesveloria]
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

ARCHIVE_PAGES: dict[str, list[str]] = {
    "Issey Miyake": [
        "https://www.jamesveloria.com/sold-archive-issey-miyake",
    ],
    "Comme des Garcons": [
        "https://www.jamesveloria.com/sold-archive-comme-des-garcons",
    ],
    "Jean Paul Gaultier": [
        "https://www.jamesveloria.com/sold-archive-jean-paul-gaultier",
        "https://www.jamesveloria.com/sold-archive-jean-paul-gaultier-pt-2",
    ],
    "Helmut Lang": [
        "https://www.jamesveloria.com/sold-archive-helmut-lang",
    ],
    "Vivienne Westwood": [
        "https://www.jamesveloria.com/sold-archive-vivienne-westwood",
        "https://www.jamesveloria.com/sold-archive-vivienne-westwood-pt-2",
    ],
    "Yohji Yamamoto": [
        "https://www.jamesveloria.com/sold-archive-yohji-yamamoto",
    ],
    "Thierry Mugler": [
        "https://www.jamesveloria.com/sold-archive-thierry-mugler",
    ],
    "Maison Margiela": [
        "https://www.jamesveloria.com/sold-archive-maison-martin-margiela",
    ],
    "Prada": [
        "https://www.jamesveloria.com/sold-archive-prada",
    ],
    "Dolce & Gabbana": [
        "https://www.jamesveloria.com/sold-archive-dolce-gabbana",
    ],
    "Versace": [
        "https://www.jamesveloria.com/sold-archive-versace",
    ],
    "Gucci": [
        "https://www.jamesveloria.com/sold-archive-gucci",
    ],
    "Roberto Cavalli": [
        "https://www.jamesveloria.com/sold-archive-roberto-cavalli",
    ],
    "Moschino": [
        "https://www.jamesveloria.com/sold-archive-moschino",
    ],
    "Dries Van Noten": [
        "https://www.jamesveloria.com/sold-archive-dries-van-noten",
    ],
    "Alexander McQueen": [
        "https://www.jamesveloria.com/sold-archive-alexander-mcqueen",
    ],
    "John Galliano": [
        "https://www.jamesveloria.com/sold-archive-john-galliano",
    ],
    "Miscellaneous": [
        "https://www.jamesveloria.com/sold-archive-miscellaneous",
    ],
}

SEASON_PATTERN = re.compile(
    r"\b((?:S/S|F/W|SS|FW|AW|A/W|Pre-Fall|Resort|Cruise)\s*'?\d{2,4})\b"
    r"|\b(\d{2,4}s)\b"
    r"|\b((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

PRICE_PATTERN = re.compile(r"\$(\d[\d,]*(?:\.\d{2})?)")


def _extract_season(title: str) -> str:
    """Extract season/year from a product title."""
    match = SEASON_PATTERN.search(title)
    if match:
        return (match.group(1) or match.group(2) or match.group(3)).strip()
    return ""


def _extract_price(text: str) -> str:
    """Extract price from listing text."""
    match = PRICE_PATTERN.search(text)
    return match.group(0) if match else ""


def _clean_product_name(title: str, brand: str) -> str:
    """Clean up the product title for use as product_name."""
    cleaned = title.strip()
    price_match = PRICE_PATTERN.search(cleaned)
    if price_match:
        cleaned = cleaned[: price_match.start()].strip()
    cleaned = re.sub(r"\s*sold\s*out\s*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def _scrape_listing_page(
    client: httpx.AsyncClient, url: str
) -> dict | None:
    """Fetch a single product page and extract detailed info + images."""
    try:
        resp = await client.get(url, follow_redirects=True, timeout=30.0)
        if resp.status_code != 200:
            logger.warning("Failed to fetch %s: HTTP %d", url, resp.status_code)
            return None
    except Exception as e:
        logger.error("Request error for %s: %s", url, e)
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    images = []
    for img in soup.find_all("img"):
        src = img.get("data-src") or img.get("src") or ""
        if not src:
            continue
        if "squarespace-cdn.com" in src or "images.squarespace-cdn" in src:
            clean_src = src.split("?")[0]
            if clean_src not in images:
                images.append(clean_src)

    # Also check for product gallery images in meta tags
    for meta in soup.find_all("meta", property="og:image"):
        content = meta.get("content", "")
        if content:
            clean_src = content.split("?")[0]
            if clean_src not in images:
                images.insert(0, clean_src)

    description_parts = []
    product_desc = soup.find("div", class_=re.compile(r"product-description|ProductItem-details"))
    if product_desc:
        for p in product_desc.find_all("p"):
            text = p.get_text(strip=True)
            if text and not text.startswith("Add to Cart"):
                description_parts.append(text)

    return {
        "images": images,
        "description": "\n".join(description_parts),
        "url": url,
    }


async def _scrape_archive_page(
    client: httpx.AsyncClient, url: str, brand: str
) -> list[dict]:
    """Scrape a single archive listing page for product links and basic info."""
    try:
        resp = await client.get(url, follow_redirects=True, timeout=30.0)
        if resp.status_code != 200:
            logger.warning("Failed to fetch archive page %s: HTTP %d", url, resp.status_code)
            return []
    except Exception as e:
        logger.error("Request error for %s: %s", url, e)
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    listings = []

    for link in soup.find_all("a", href=True):
        href = link["href"]
        text = link.get_text(strip=True)

        if not text or "sold out" not in text.lower():
            continue

        if not href.startswith("http"):
            href = f"https://www.jamesveloria.com{href}"

        product_name = _clean_product_name(text, brand)
        price = _extract_price(text)
        season = _extract_season(product_name)

        if not product_name:
            continue

        # Try to get thumbnail image from the link
        img_tag = link.find("img")
        thumbnail = ""
        if img_tag:
            thumbnail = img_tag.get("data-src") or img_tag.get("src") or ""
            if thumbnail:
                thumbnail = thumbnail.split("?")[0]

        listings.append({
            "brand": brand,
            "title": product_name,
            "product_name": product_name,
            "price": price,
            "season": season,
            "category": "clothing",
            "image_url": thumbnail,
            "detail_url": href,
            "source": "jamesveloria",
        })

    logger.info("Found %d listings on %s", len(listings), url)
    return listings


async def _enrich_with_images(
    client: httpx.AsyncClient,
    listings: list[dict],
    delay: float = 1.0,
) -> list[dict]:
    """Visit each product page to get full-size images."""
    enriched = 0
    for i, listing in enumerate(listings):
        detail_url = listing.get("detail_url", "")
        if not detail_url:
            continue

        detail = await _scrape_listing_page(client, detail_url)
        if detail and detail["images"]:
            listing["image_url"] = detail["images"][0]
            listing["all_images"] = detail["images"]
            if detail["description"]:
                listing["description"] = detail["description"]
            enriched += 1

        if (i + 1) % 20 == 0:
            logger.info("Enriched %d/%d listings with images", enriched, i + 1)

        await asyncio.sleep(delay)

    logger.info("Image enrichment complete: %d/%d have images", enriched, len(listings))
    return listings


async def scrape_james_veloria(
    output_dir: str = "scraped_data/jamesveloria",
    brands: list[str] | None = None,
    enrich_images: bool = True,
    delay: float = 1.0,
):
    """Scrape all (or selected) sold archive pages from James Veloria."""
    os.makedirs(output_dir, exist_ok=True)

    target_brands = brands or list(ARCHIVE_PAGES.keys())

    client = httpx.AsyncClient(
        timeout=30.0,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        },
    )

    try:
        for brand in target_brands:
            pages = ARCHIVE_PAGES.get(brand)
            if not pages:
                logger.warning("No archive pages configured for brand: %s", brand)
                continue

            all_listings: list[dict] = []
            for page_url in pages:
                listings = await _scrape_archive_page(client, page_url, brand)
                all_listings.extend(listings)
                await asyncio.sleep(delay)

            if not all_listings:
                logger.info("No listings found for %s", brand)
                continue

            if enrich_images:
                logger.info("Enriching %d %s listings with product images...", len(all_listings), brand)
                all_listings = await _enrich_with_images(client, all_listings, delay=delay)

            slug = brand.lower().replace(" ", "_").replace("&", "and")
            out_path = os.path.join(output_dir, f"{slug}.json")
            with open(out_path, "w") as f:
                json.dump(all_listings, f, indent=2)

            logger.info("Saved %d listings for %s → %s", len(all_listings), brand, out_path)

    finally:
        await client.aclose()

    logger.info("James Veloria scrape complete")


def main():
    parser = argparse.ArgumentParser(description="James Veloria sold archive scraper")
    parser.add_argument(
        "--output-dir", default="scraped_data/jamesveloria",
        help="Output directory for scraped JSON files",
    )
    parser.add_argument(
        "--brands", nargs="+",
        help="Specific brands to scrape (default: all)",
    )
    parser.add_argument(
        "--no-images", action="store_true",
        help="Skip visiting individual product pages for full-size images",
    )
    parser.add_argument(
        "--delay", type=float, default=1.0,
        help="Delay between requests in seconds (default: 1.0)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    asyncio.run(
        scrape_james_veloria(
            output_dir=args.output_dir,
            brands=args.brands,
            enrich_images=not args.no_images,
            delay=args.delay,
        )
    )


if __name__ == "__main__":
    main()
