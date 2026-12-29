import csv
import io
from dataclasses import dataclass
from pathlib import Path
import pymupdf

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


@dataclass
class LoadedDocument:
    text: str
    metadata: dict


class UnsupportedFileTypeError(ValueError):
    pass


def decode_bytes(raw_bytes: bytes) -> str:
    # Try UTF-8 first, then fall back to latin-1 so special characters don't crash
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def load_pdf(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    docs = []
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(
                    LoadedDocument(
                        text=text,
                        metadata={
                            "source": filename,
                            "file_type": "pdf",
                            "page": page_number,
                        },
                    )
                )
    return docs


def load_text_file(raw_bytes: bytes, filename: str, file_type: str) -> list[LoadedDocument]:
    text = decode_bytes(raw_bytes).strip()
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


def load_csv(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    text_content = decode_bytes(raw_bytes).strip()
    if not text_content:
        return []

    rows = list(csv.reader(io.StringIO(text_content)))
    if not rows:
        return []

    headers = rows[0]
    lines = []
    for row_number, row in enumerate(rows[1:], start=1):
        row_parts = []
        for col_index, value in enumerate(row):
            col_name = headers[col_index] if col_index < len(headers) else f"col_{col_index}"
            row_parts.append(f"{col_name}: {value}")
        lines.append(f"Row {row_number}: " + " | ".join(row_parts))

    final_text = "\n".join(lines) if lines else ", ".join(headers)
    return [
        LoadedDocument(
            text=final_text,
            metadata={
                "source": filename,
                "file_type": "csv",
                "page": 1,
            },
        )
    ]


def load_document(raw_bytes: bytes, filename: str) -> list[LoadedDocument]:
    """Read an uploaded file (PDF, TXT, MD, or CSV) and return its extracted text."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(f"Unsupported file type '{ext}'. Allowed: {allowed}")

    if ext == ".pdf":
        return load_pdf(raw_bytes, filename)
    if ext in (".txt", ".md"):
        return load_text_file(raw_bytes, filename, ext.lstrip("."))
    return load_csv(raw_bytes, filename)
