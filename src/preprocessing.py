import re

import numpy as np
from langdetect import detect, LangDetectException
from sentence_transformers import SentenceTransformer

import config
from src import masker

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def sanitize(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    if config.MASK_BROKER_NAMES:
        text = masker.mask_broker_names(text)
    if len(text) > 2000:
        text = text[:2000]
    return text


def detect_language(text: str) -> str:
    if len(text.strip()) < 3:
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def make_embedding_text(text: str, rating: int, locale: str) -> str:
    return f"Rating: {rating} | Locale: {locale} | {text}"


def preprocess(review: dict) -> dict:
    text_raw = str(review.get("text", ""))
    rating = int(review.get("rating", 1))
    locale = str(review.get("locale", "en"))

    text_clean = sanitize(text_raw)
    empty = len(text_clean.strip()) == 0

    lang = detect_language(text_clean) if not empty else "unknown"

    if empty:
        embedding = np.zeros(768, dtype=np.float32)
    else:
        emb_text = make_embedding_text(text_clean, rating, locale)
        model = _get_model()
        embedding = model.encode(emb_text, show_progress_bar=False).astype(np.float32)

    return {
        "text_clean": text_clean,
        "text_length": len(text_clean),
        "lang": lang,
        "embedding": embedding,
        "empty": empty,
        "rating": rating,
        "locale": locale,
    }