from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
import pymupdf

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


@dataclass
class LoadedDocument:
    """A section/page of extracted text with source metadata."""

    text: str
    metadata: dict[str, str | int]


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _load_pdf(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    docs: list[LoadedDocument] = []
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(
                    LoadedDocument(
                        text=text,
                        metadata={
                            "source": filename,
                            "file_type": "pdf",
                            "page": page_idx,
                        },
                    )
                )
    return docs


def _load_text(raw_bytes: bytes, filename: str, file_type: str) -> list[LoadedDocument]:
    text = _decode_text(raw_bytes).strip()
    if not text:
        return []
    return [
        LoadedDocument(
            text=text,
            metadata={
                "source": filename,
                "file_type": file_type,
                "page": 1,
            },
        )
    ]


def _load_csv(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    decoded = _decode_text(raw_bytes).strip()
    if not decoded:
        return []

    reader = csv.reader(io.StringIO(decoded))
    rows = list(reader)
    if not rows:
        return []

    headers = rows[0]
    formatted_rows: list[str] = []
    for row_idx, row in enumerate(rows[1:], start=1):
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i}'}: {val}"
            for i, val in enumerate(row)
        ]
        formatted_rows.append(f"Row {row_idx}: " + " | ".join(pairs))

    text = "\n".join(formatted_rows) if formatted_rows else ", ".join(headers)
    return [
        LoadedDocument(
            text=text,
            metadata={
                "source": filename,
                "file_type": "csv",
                "page": 1,
            },
        )
    ]


def load_document(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    """Load a PDF, TXT, Markdown, or CSV file from raw bytes into LoadedDocument sections."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return _load_pdf(raw_bytes, filename)
    if ext in {".txt", ".md"}:
        return _load_text(raw_bytes, filename, ext.lstrip("."))
    return _load_csv(raw_bytes, filename)
