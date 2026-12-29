from __future__ import annotations

from dataclasses import dataclass
from rag.loader import LoadedDocument


@dataclass
class TextChunk:
    """A chunk of text ready for embedding and storage."""

    text: str
    metadata: dict[str, str | int]


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0] if separators else ""
    rest_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, rest_seps)

    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                chunks.extend(_split_recursive(part, chunk_size, rest_seps))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)
    return chunks


def _apply_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap <= 0 or len(pieces) <= 1:
        return pieces

    overlapped: list[str] = [pieces[0]]
    for piece in pieces[1:]:
        prev = overlapped[-1]
        tail = prev[-chunk_overlap:]
        combined = f"{tail} {piece}".strip()
        if len(combined) <= chunk_size + chunk_overlap:
            overlapped.append(combined)
        else:
            overlapped.append(piece)
    return overlapped


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Split loaded document sections into overlapping text chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    separators = ["\n\n", "\n", ". ", " ", ""]
    all_chunks: list[TextChunk] = []
    chunk_index = 0

    for doc in documents:
        raw_pieces = _split_recursive(doc.text, chunk_size, separators)
        pieces = _apply_overlap(raw_pieces, chunk_size, chunk_overlap)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            meta = dict(doc.metadata)
            meta["chunk_index"] = chunk_index
            all_chunks.append(TextChunk(text=cleaned, metadata=meta))
            chunk_index += 1

    return all_chunks
