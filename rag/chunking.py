"""Split label sections into overlapping chunks at sentence boundaries."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    label_id: str
    generic_name: str
    section: str
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy sentence packing up to `size` chars; the last `overlap` chars carry into the next chunk."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    sentences = _SENTENCE_END.split(text)
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > size:  # a single very long "sentence" (tables flattened into text)
            head, sentence = sentence[:size], sentence[size - overlap:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunks_from_snapshot(path: Path, size: int, overlap: int) -> Iterator[Chunk]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            for section, text in doc["sections"].items():
                for i, piece in enumerate(split_text(text, size, overlap)):
                    # Prefix with drug and section so a chunk read alone still says what it's about.
                    body = f"{doc['generic_name']} ({section.replace('_', ' ')}): {piece}"
                    cid = hashlib.sha256(f"{doc['id']}|{section}|{i}|{body}".encode()).hexdigest()[:20]
                    yield Chunk(cid, doc["id"], doc["generic_name"], section, body)
