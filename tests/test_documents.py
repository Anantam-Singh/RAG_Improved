import io

import pytest

from precisionrag.documents import UnsupportedFile, chunk_text, extract_text, slugify


def test_html_drops_scripts_and_keeps_paragraphs():
    html = b"<html><head><title>x</title><style>p{}</style></head><body><p>First para.</p><script>bad()</script>" \
           b"<p>Second&nbsp;para.</p></body></html>"
    text = extract_text("page.html", html)
    assert "bad()" not in text and "First para." in text and "Second" in text
    assert "\n" in text                                     # block tags become line breaks


def test_text_files_decode_with_bom_and_collapse_whitespace():
    assert extract_text("notes.txt", "﻿Hello   world\n\n\n\nBye".encode("utf-8")) == "Hello world\n\nBye"


def test_docx_is_read(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Refunds take 14 days.")
    d.add_paragraph("Shipping is free over $50.")
    buf = io.BytesIO()
    d.save(buf)
    text = extract_text("policy.docx", buf.getvalue())
    assert "Refunds take 14 days." in text and "Shipping is free" in text


def test_unsupported_extension_is_rejected():
    with pytest.raises(UnsupportedFile):
        extract_text("archive.zip", b"PK")


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(100))   # 700 words
    chunks = chunk_text(text, chunk_words=100, overlap_words=20)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert len(chunks) >= 7
    first_tail = chunks[0].split()[-14:]                    # the last two sentences come back at the next start
    assert " ".join(first_tail) in chunks[1]


def test_one_huge_sentence_is_split_on_words():
    chunks = chunk_text("word " * 450, chunk_words=200, overlap_words=50)
    assert len(chunks) == 3 and all(len(c.split()) <= 200 for c in chunks)


def test_short_text_is_one_chunk_and_slug_is_safe():
    assert chunk_text("Just one short note.") == ["Just one short note."]
    assert slugify("Q3 Report (FINAL) v2.PDF") == "q3-report-final-v2"
    assert slugify("???.txt") == "document"
