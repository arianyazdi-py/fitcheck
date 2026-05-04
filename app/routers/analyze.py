import logging

from fastapi import APIRouter, File, UploadFile, HTTPException

from app.models.schemas import AnalyzeResponse
from app.services.openai_service import analyze_image

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_outfit(image: UploadFile = File(...)):
    logger.info("POST /analyze — file=%s, content_type=%s", image.filename, image.content_type)

    if image.content_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
        logger.warning("Rejected: unsupported format %s", image.content_type)
        raise HTTPException(status_code=400, detail="Unsupported image format. Use JPEG, PNG, WebP, or GIF.")

    contents = await image.read()
    logger.info("Image size: %d bytes", len(contents))

    if len(contents) < 1024:
        logger.warning("Rejected: image too small (%d bytes)", len(contents))
        raise HTTPException(status_code=400, detail="Image too small — must be at least 1 KB.")
    if len(contents) > 20 * 1024 * 1024:
        logger.warning("Rejected: image too large (%d bytes)", len(contents))
        raise HTTPException(status_code=400, detail="Image too large — max 20 MB.")

    try:
        result = await analyze_image(contents, image.content_type)
        logger.info("Analysis complete: %d items identified", len(result.get("items", [])))
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    return result
