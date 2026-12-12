
import re

def clean_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text
