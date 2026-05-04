import io
import logging
import math

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

IMAGE_EMBEDDING_DIM = 512
TEXT_EMBEDDING_DIM = 384

_image_model: CLIPModel | None = None
_image_processor: CLIPProcessor | None = None
_text_model = None
_text_tokenizer = None


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_image_model():
    global _image_model, _image_processor
    if _image_model is not None:
        return

    model_name = "patrickjohncyh/fashion-clip"
    logger.info("Loading FashionCLIP model: %s", model_name)
    device = _get_device()
    _image_processor = CLIPProcessor.from_pretrained(model_name)
    _image_model = CLIPModel.from_pretrained(model_name).to(device)
    _image_model.eval()
    logger.info("FashionCLIP loaded on %s", device)


def _load_text_model():
    global _text_model, _text_tokenizer
    if _text_model is not None:
        return

    from sentence_transformers import SentenceTransformer

    model_name = "all-MiniLM-L6-v2"
    logger.info("Loading sentence-transformer: %s", model_name)
    _text_model = SentenceTransformer(model_name)
    logger.info("Sentence-transformer loaded")


def _has_nan(tensor_or_list) -> bool:
    if isinstance(tensor_or_list, torch.Tensor):
        return bool(torch.isnan(tensor_or_list).any())
    return any(math.isnan(v) for v in tensor_or_list)


def _run_vision_forward(image: Image.Image, device: str) -> list[float]:
    inputs = _image_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    model_on = next(_image_model.parameters()).device.type
    if device != model_on:
        _image_model.to(device)

    with torch.no_grad():
        pixel_values = inputs["pixel_values"].to(device)
        vision_outputs = _image_model.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs[1]
        if _has_nan(pooled):
            return []
        embedding = _image_model.visual_projection(pooled)
        norm = embedding.norm(p=2, dim=-1, keepdim=True)
        norm = torch.clamp(norm, min=1e-8)
        embedding = embedding / norm

    result = embedding.squeeze().cpu().tolist()
    if _has_nan(result):
        return []
    return result


_nan_streak = 0
_MAX_NAN_STREAK = 5


def _reset_image_model():
    """Force a full reload of the image model (clears corrupted weights)."""
    global _image_model, _image_processor, _nan_streak
    logger.warning("Resetting FashionCLIP model due to persistent NaN outputs")
    _image_model = None
    _image_processor = None
    _nan_streak = 0
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    _load_image_model()


def embed_image(image_bytes: bytes) -> list[float]:
    global _nan_streak
    _load_image_model()
    device = _get_device()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    result = _run_vision_forward(image, device)

    if not result and device != "cpu":
        logger.warning("NaN from %s, retrying on CPU", device)
        original_device = device
        result = _run_vision_forward(image, "cpu")
        _image_model.to(original_device)

    if not result:
        _nan_streak += 1
        if _nan_streak >= _MAX_NAN_STREAK:
            _reset_image_model()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            result = _run_vision_forward(image, _get_device())
    else:
        _nan_streak = 0

    return result


def embed_image_from_path(image_path: str) -> list[float]:
    with open(image_path, "rb") as f:
        return embed_image(f.read())


def embed_text_clip(text_input: str) -> list[float]:
    """Encode text using FashionCLIP's text encoder (512d, same space as image embeddings)."""
    _load_image_model()
    device = _get_device()

    inputs = _image_processor(text=[text_input], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)

    with torch.no_grad():
        text_outputs = _image_model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        pooled = text_outputs[1]
        embedding = _image_model.text_projection(pooled)
        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True)

    return embedding.squeeze().cpu().tolist()


def embed_text(text: str) -> list[float]:
    _load_text_model()
    embedding = _text_model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def embed_texts_batch(texts: list[str]) -> list[list[float]]:
    _load_text_model()
    embeddings = _text_model.encode(texts, normalize_embeddings=True, batch_size=32)
    return embeddings.tolist()


def compute_text_similarity(embedding_a: list[float], embedding_b: list[float]) -> float:
    a = torch.tensor(embedding_a)
    b = torch.tensor(embedding_b)
    return torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
