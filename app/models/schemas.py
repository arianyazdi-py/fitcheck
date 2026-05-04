from pydantic import BaseModel


class ClothingItem(BaseModel):
    category: str
    color: str
    material: str
    pattern: str = "solid"
    style: str
    brand: str = "unknown"
    details: list[str] = []


class AnalyzeResponse(BaseModel):
    items: list[ClothingItem]


class SearchRequest(BaseModel):
    category: str
    color: str
    material: str
    pattern: str = "solid"
    style: str
    brand: str = "unknown"
    details: list[str] = []


class ListingResult(BaseModel):
    title: str
    price: str
    currency: str = "USD"
    condition: str
    image_url: str
    listing_url: str


class SearchResponse(BaseModel):
    query_used: str
    results: list[ListingResult]


class CatalogMatch(BaseModel):
    catalog_item_id: str
    brand: str
    product_name: str
    season: str = ""
    category: str = ""
    confidence: float
    visual_score: float
    text_score: float
    image_url: str = ""
    source: str = ""


class MatchResponse(BaseModel):
    matches: list[CatalogMatch]
    fallback: bool


class CatalogStats(BaseModel):
    total_items: int
    brands: list[str]
    items_per_brand: dict[str, int]
