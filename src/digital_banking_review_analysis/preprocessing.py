import re
import unicodedata


def preprocess_text(text: str) -> str:
    """Normalize text before sentiment prediction."""

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text