"""User documents: turn an uploaded file into clean text, then into overlapping chunks that the retriever can rank.

Supported: PDF, Word (.docx), plain text, Markdown and HTML. Chunks follow sentence boundaries, are about
`chunk_words` long and share `overlap_words` with the previous chunk, so an answer that straddles a boundary is
still found in one piece.
"""
from __future__ import annotations

import io
import re
from html.parser import HTMLParser
from pathlib import Path

ALLOWED = {".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm"}


class UnsupportedFile(ValueError):
    pass


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "head", "svg"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "pre"}

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_text(filename: str, data: bytes) -> str:
    """File bytes → plain text with paragraph breaks kept as newlines."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise UnsupportedFile(f"{ext or 'no extension'} is not supported (use {', '.join(sorted(ALLOWED))})")
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    elif ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        text = "\n\n".join(p.text for p in doc.paragraphs)
    elif ext in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(_decode(data))
        text = "".join(parser.parts)
    else:
        text = _decode(data)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])|\n{2,}")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def chunk_text(text: str, chunk_words: int = 180, overlap_words: int = 40) -> list[str]:
    """Sentence-aware chunks of about chunk_words words; each starts with the last ~overlap_words of the previous one.
    A single sentence longer than chunk_words is split on word boundaries."""
    units: list[list[str]] = []
    for s in sentences(text):
        words = s.split()
        while len(words) > chunk_words:
            units.append(words[:chunk_words])
            words = words[chunk_words - overlap_words:]
        if words:
            units.append(words)
    chunks, cur = [], []
    for u in units:
        if cur and len(cur) + len(u) > chunk_words:
            chunks.append(" ".join(cur))
            tail = cur[-overlap_words:] if overlap_words else []
            cur = tail + u if len(tail) + len(u) <= chunk_words else list(u)
        else:
            cur += u
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def slugify(name: str) -> str:
    stem = Path(name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return slug[:60] or "document"
