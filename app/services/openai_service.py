import base64
import json
import logging
import os

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CLASSIFICATION_PROMPT = """You are a fashion expert. Analyze this outfit photo and identify every distinct clothing item and accessory visible.

For each item, provide:
- category (e.g. jacket, t-shirt, jeans, sneakers, hat, bag)
- color (primary color)
- material (e.g. leather, denim, cotton, polyester, suede)
- pattern (e.g. solid, striped, plaid, floral, graphic)
- style (e.g. bomber, slim-fit, oversized, high-top, cropped)
- brand (if identifiable from logos/tags, otherwise "unknown")

Return ONLY valid JSON in this format:
{
  "items": [
    {
      "category": "...",
      "color": "...",
      "material": "...",
      "pattern": "...",
      "style": "...",
      "brand": "..."
    }
  ]
}"""

DETAIL_PROMPT_TEMPLATE = """You are a fashion product analyst performing clothing identification for a secondhand shopping app. This is a standard fashion analysis task.

Looking at this outfit photo, focus specifically on the {color} {material} {style} {category}.

What are the distinctive visual details of this {category}? Consider: distressing, hardware, stitching, fit, wash, texture, embellishments, logos, prints, collar/cuff style, closures, buckle type, etc.

You MUST return ONLY a valid JSON array of short detail strings (max 6), e.g.:
["distressed finish", "oversized fit", "ribbed cuffs", "matte black hardware"]

If you cannot identify details, return: []"""


async def analyze_image(image_bytes: bytes, content_type: str = "image/jpeg") -> dict:
    logger.info("Starting GPT-4o analysis, image size=%d bytes, type=%s", len(image_bytes), content_type)
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    media_type = content_type if content_type in ("image/jpeg", "image/png", "image/webp", "image/gif") else "image/jpeg"

    logger.info("Pass 1: Classification request to GPT-4o (detail=high)")
    classification = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": CLASSIFICATION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{base64_image}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        max_tokens=1000,
        temperature=0.2,
    )

    raw = classification.choices[0].message.content.strip()
    logger.debug("Pass 1 raw response: %s", raw[:500])
    raw = raw.removeprefix("```json").removesuffix("```").strip()
    try:
        items_data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("Pass 1 JSON parse failed: %s — raw: %s", e, raw[:300])
        raise
    items = items_data.get("items", [])
    logger.info("Pass 1 complete: %d items found", len(items))

    for item in items:
        item_desc = f"{item.get('color', '')} {item.get('material', '')} {item.get('style', '')} {item.get('category', '')}".strip()
        logger.info("Pass 2: Detail extraction for '%s' (detail=low)", item_desc)

        detail_prompt = DETAIL_PROMPT_TEMPLATE.format(
            color=item.get("color", ""),
            material=item.get("material", ""),
            style=item.get("style", ""),
            category=item.get("category", ""),
        )

        detail_resp = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": detail_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
            max_tokens=300,
            temperature=0.3,
        )

        detail_raw = detail_resp.choices[0].message.content.strip()
        logger.debug("Pass 2 raw response for '%s': %s", item_desc, detail_raw[:300])
        detail_raw = detail_raw.removeprefix("```json").removesuffix("```").strip()
        try:
            item["details"] = json.loads(detail_raw)
        except json.JSONDecodeError as e:
            logger.error("Pass 2 JSON parse failed for '%s': %s — raw: %s", item_desc, e, detail_raw[:200])
            item["details"] = []
        logger.info("Pass 2 complete for '%s': %d details", item_desc, len(item["details"]))

    return {"items": items}
