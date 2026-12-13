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

ALLOWED = {".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".tsv", ".xlsx", ".pptx"}
MAX_ROWS = 20_000            # per spreadsheet: a bigger table belongs in a database, not a document index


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


def _rows_text(rows: list[list[str]], title: str = "") -> str:
    """A table as one line per row, each value labelled with its column ("Plan: Pro; Price: 49"), so any chunk of
    rows still says what each number means. The first non-empty row is taken as the header."""
    rows = [[str(c).strip() if c is not None else "" for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    head, out = rows[0], [title] if title else []
    names = [h or f"Column {i + 1}" for i, h in enumerate(head)]
    for r in rows[1:MAX_ROWS + 1]:
        cells = [f"{names[i] if i < len(names) else f'Column {i + 1}'}: {v}" for i, v in enumerate(r) if v]
        if cells:
            out.append("; ".join(cells) + ".")
    if len(rows) - 1 > MAX_ROWS:
        out.append(f"(only the first {MAX_ROWS} rows are included)")
    return "\n".join(out)


def _csv(text: str, delimiter: str | None) -> str:
    import csv
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    return _rows_text(list(csv.reader(io.StringIO(text), delimiter=delimiter)))


def _xlsx(data: bytes) -> str:
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)   # values, not formulas
    parts = []
    for ws in wb.worksheets:
        rows = [list(r) for _, r in zip(range(MAX_ROWS + 1), ws.iter_rows(values_only=True))]
        if t := _rows_text(rows, f"Sheet: {ws.title}"):
            parts.append(t)
    wb.close()
    return "\n\n".join(parts)


def _pptx(data: bytes) -> str:
    from pptx import Presentation
    deck, parts = Presentation(io.BytesIO(data)), []
    for n, slide in enumerate(deck.slides, 1):
        lines = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                lines += [p.text for p in shape.text_frame.paragraphs if p.text.strip()]
            elif getattr(shape, "has_table", False) and shape.has_table:
                lines.append(_rows_text([[c.text for c in r.cells] for r in shape.table.rows]))
        if slide.has_notes_slide and (notes := slide.notes_slide.notes_text_frame.text.strip()):
            lines.append(f"Speaker notes: {notes}")
        if lines:
            parts.append(f"Slide {n}: " + "\n".join(lines))
    return "\n\n".join(parts)


def _docx(data: bytes) -> str:
    """Paragraphs and tables in document order (tables used to be dropped)."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    doc, parts = Document(io.BytesIO(data)), []
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts.append(Paragraph(el, doc).text)
        elif tag == "tbl":
            t = Table(el, doc)
            parts.append(_rows_text([[c.text for c in r.cells] for r in t.rows]))
    return "\n\n".join(parts)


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
        text = _docx(data)
    elif ext in (".csv", ".tsv"):
        text = _csv(_decode(data), "\t" if ext == ".tsv" else None)
    elif ext == ".xlsx":
        text = _xlsx(data)
    elif ext == ".pptx":
        text = _pptx(data)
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
