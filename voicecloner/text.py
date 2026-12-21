"""Split a script into short pieces the model can speak reliably."""
import re

MAX_CHARS = 280


def split_text(text, max_chars=MAX_CHARS):
    pieces = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = re.sub(r"\s+", " ", para).strip()
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            for part in _split_long(sentence, max_chars):
                if current and len(current) + 1 + len(part) > max_chars:
                    pieces.append(current)
                    current = part
                else:
                    current = f"{current} {part}".strip()
        if current:
            pieces.append(current)
    return pieces


def _split_long(sentence, max_chars):
    while len(sentence) > max_chars:
        window = sentence[: max_chars + 1]
        cut = max(window.rfind(c) for c in (", ", "; ", ": "))
        cut = cut + 1 if cut > 0 else window.rfind(" ")
        if cut <= 0:
            cut = max_chars
        yield sentence[:cut].strip()
        sentence = sentence[cut:].strip()
    if sentence:
        yield sentence
