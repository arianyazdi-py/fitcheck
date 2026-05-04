"""
Clothing detection via Grounding DINO — replaces GPT-4o bounding boxes with
precise, pixel-level detections for each garment in an outfit photo.
"""

import io
import logging
from typing import TypedDict

import torch
from PIL import Image
from transformers import AutoProcessor, GroundingDinoForObjectDetection

logger = logging.getLogger(__name__)

_model: GroundingDinoForObjectDetection | None = None
_processor: AutoProcessor | None = None

MODEL_NAME = "IDEA-Research/grounding-dino-tiny"

CLOTHING_PROMPT = (
    "jacket . coat . blazer . vest . parka . bomber jacket . "
    "t-shirt . shirt . sweater . hoodie . sweatshirt . polo . tank top . blouse . "
    "jeans . pants . trousers . shorts . joggers . skirt . "
    "sneakers . boots . shoes . loafers . sandals . "
    "hat . cap . beanie . "
    "bag . belt . scarf . sunglasses"
)

BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.4


class Detection(TypedDict):
    label: str
    bbox: list[float]  # [top, left, bottom, right] normalized 0-1
    confidence: float


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model():
    global _model, _processor
    if _model is not None:
        return

    logger.info("Loading Grounding DINO: %s", MODEL_NAME)
    _processor = AutoProcessor.from_pretrained(MODEL_NAME)
    device = _get_device()
    # Grounding DINO can have issues on MPS, fall back to CPU if needed
    try:
        _model = GroundingDinoForObjectDetection.from_pretrained(MODEL_NAME).to(device)
    except Exception:
        logger.warning("Failed to load on %s, falling back to CPU", device)
        device = "cpu"
        _model = GroundingDinoForObjectDetection.from_pretrained(MODEL_NAME).to(device)
    _model.eval()
    logger.info("Grounding DINO loaded on %s", device)


def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Simple NMS to remove overlapping detections of the same label."""
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[Detection] = []

    for det in sorted_dets:
        t1, l1, b1, r1 = det["bbox"]
        should_keep = True
        for existing in kept:
            t2, l2, b2, r2 = existing["bbox"]
            inter_t = max(t1, t2)
            inter_l = max(l1, l2)
            inter_b = min(b1, b2)
            inter_r = min(r1, r2)
            if inter_b <= inter_t or inter_r <= inter_l:
                continue
            inter_area = (inter_b - inter_t) * (inter_r - inter_l)
            area1 = (b1 - t1) * (r1 - l1)
            area2 = (b2 - t2) * (r2 - l2)
            union = area1 + area2 - inter_area
            iou = inter_area / union if union > 0 else 0
            if iou > iou_threshold:
                should_keep = False
                break
        if should_keep:
            kept.append(det)

    return kept


def detect_clothing(
    image_bytes: bytes,
    box_threshold: float = BOX_THRESHOLD,
    text_threshold: float = TEXT_THRESHOLD,
    prompt: str | None = None,
) -> list[Detection]:
    """Detect clothing items in an image, returning normalized bounding boxes.

    Returns list of Detection dicts with label, bbox [top, left, bottom, right]
    (normalized 0-1), and confidence score.
    """
    _load_model()
    device = next(_model.parameters()).device

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = image.size

    text = prompt or CLOTHING_PROMPT
    inputs = _processor(images=image, text=text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = _model(**inputs)

    results = _processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(h, w)],
    )[0]

    detections: list[Detection] = []
    for score, label, box in zip(
        results["scores"], results["labels"], results["boxes"]
    ):
        x1, y1, x2, y2 = box.tolist()
        # Convert from pixel coords to normalized [top, left, bottom, right]
        detections.append(
            Detection(
                label=label.strip(),
                bbox=[y1 / h, x1 / w, y2 / h, x2 / w],
                confidence=round(score.item(), 4),
            )
        )

    detections = _nms(detections, NMS_IOU_THRESHOLD)
    logger.info("Detected %d clothing items", len(detections))
    return detections
