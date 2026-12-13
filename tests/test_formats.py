"""Spreadsheets, slide decks and Word tables become searchable text that keeps each value's meaning."""
import io

from precisionrag.documents import ALLOWED, extract_text


def test_csv_rows_keep_their_column_names():
    text = extract_text("prices.csv", b"Plan;Price per month;Seats\nStarter;19;3\nPro;49;10\n;;\n")
    assert text.splitlines() == ["Plan: Starter; Price per month: 19; Seats: 3.", "Plan: Pro; Price per month: 49; Seats: 10."]


def test_xlsx_every_sheet_with_values_not_formulas():
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active; ws.title = "Offices"
    ws.append(["City", "Desks", "Total"]); ws.append(["Paris", 40, "=B2*2"])
    wb.create_sheet("Holidays").append(["Date", "Name"])
    wb["Holidays"].append(["2026-12-25", "Christmas"])
    b = io.BytesIO(); wb.save(b)
    text = extract_text("company.xlsx", b.getvalue())
    assert "Sheet: Offices\nCity: Paris; Desks: 40" in text and "Sheet: Holidays\nDate: 2026-12-25; Name: Christmas." in text


def test_pptx_slides_tables_and_notes():
    from pptx import Presentation
    from pptx.util import Inches
    deck = Presentation()
    s = deck.slides.add_slide(deck.slide_layouts[1])
    s.shapes.title.text = "Q3 results"; s.placeholders[1].text = "Revenue grew 12%"
    tbl = s.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    tbl.cell(0, 0).text, tbl.cell(0, 1).text, tbl.cell(1, 0).text, tbl.cell(1, 1).text = "Region", "Growth", "EMEA", "9%"
    s.notes_slide.notes_text_frame.text = "Mention the new Lisbon office."
    b = io.BytesIO(); deck.save(b)
    text = extract_text("q3.pptx", b.getvalue())
    assert text.startswith("Slide 1: Q3 results\nRevenue grew 12%") and "Region: EMEA; Growth: 9%." in text
    assert "Speaker notes: Mention the new Lisbon office." in text


def test_docx_tables_are_no_longer_dropped():
    from docx import Document
    d = Document()
    d.add_paragraph("Travel allowances")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "City", "Hotel limit", "Paris", "180 EUR"
    d.add_paragraph("Book through the portal.")
    b = io.BytesIO(); d.save(b)
    text = extract_text("travel.docx", b.getvalue())
    assert text == "Travel allowances\n\nCity: Paris; Hotel limit: 180 EUR.\n\nBook through the portal."


def test_new_types_are_accepted():
    assert {".csv", ".tsv", ".xlsx", ".pptx"} <= ALLOWED


def _scan_pdf(pages=2):
    from PIL import Image
    ims = [Image.new("RGB", (600, 800), (255, 255, 255)) for _ in range(pages)]
    b = io.BytesIO(); ims[0].save(b, "PDF", save_all=True, append_images=ims[1:]); return b.getvalue()


def test_scanned_pdf_is_read_page_by_page():
    from unittest.mock import patch
    import pytest
    from precisionrag import images
    data = _scan_pdf(2)
    assert extract_text("scan.pdf", data) == ""                     # no text layer
    with patch("precisionrag.images._vision", side_effect=[{"text": "Invoice 42\nTotal | 120 EUR"}, {"text": ""}]) as v:
        text = images.scanned_pdf_text(data)
    assert text == "Page 1:\nInvoice 42\nTotal | 120 EUR" and v.call_count == 2
    with patch("precisionrag.images._vision", return_value={"text": None, "error": "down"}), pytest.raises(images.ImageError):
        images.scanned_pdf_text(data)
    with pytest.raises(images.ImageError, match="at most 1"):
        images.scanned_pdf_text(data, max_pages=1)
