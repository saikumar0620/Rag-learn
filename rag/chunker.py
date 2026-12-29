from dataclasses import dataclass
from rag.loader import LoadedDocument


@dataclass
class TextChunk:
    text: str
    metadata: dict


def split_text_recursively(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # If no separators are left, do a hard character split
    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return split_text_recursively(text, chunk_size, remaining_seps)

    chunks = []
    current = ""

    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                chunks.extend(split_text_recursively(part, chunk_size, remaining_seps))
                current = ""
            else:
                current = part

    if current:
        chunks.append(current)

    return chunks


def add_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap <= 0 or len(pieces) <= 1:
        return pieces

    result = [pieces[0]]
    for piece in pieces[1:]:
        previous_tail = result[-1][-chunk_overlap:]
        combined = f"{previous_tail} {piece}".strip()
        if len(combined) <= chunk_size + chunk_overlap:
            result.append(combined)
        else:
            result.append(piece)
    return result


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Break loaded documents into smaller overlapping chunks for embedding."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    # Try splitting by paragraphs first, then lines, sentences, spaces, and characters
    separators = ["\n\n", "\n", ". ", " ", ""]
    all_chunks = []
    chunk_index = 0

    for doc in documents:
        raw_pieces = split_text_recursively(doc.text, chunk_size, separators)
        pieces_with_overlap = add_overlap(raw_pieces, chunk_size, chunk_overlap)

        for piece in pieces_with_overlap:
            cleaned = piece.strip()
            if not cleaned:
                continue

            meta = dict(doc.metadata)
            meta["chunk_index"] = chunk_index
            all_chunks.append(TextChunk(text=cleaned, metadata=meta))
            chunk_index += 1

    return all_chunks
