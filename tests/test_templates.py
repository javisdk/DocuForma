from pathlib import Path
import sys

from docx import Document
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "motor"))
sys.path.insert(0, str(ROOT / "web"))

from catalogo_capturas import class_label, compact_fields  # noqa: E402
from conversion import build_refined, pdf_source  # noqa: E402


def test_catalog_keeps_arbitrary_titles_without_sector_rules():
    assert compact_fields("Bomba de riego", "Sala norte", "Vista completa") == (
        "Bomba de riego",
        "Sala norte",
        "Vista completa",
    )
    assert class_label("Bomba de riego", "Sala norte") == "Bomba de riego sala norte"


def test_pdf_extracts_arbitrary_heading_text_and_exports_without_fixed_template(tmp_path, monkeypatch):
    pdf_path = tmp_path / "informe.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Informe de laboratorio")
    page.insert_text((72, 100), "Bomba de riego - inspección")
    pdf.save(pdf_path)
    pdf.close()

    sheets, notes, meta = pdf_source(pdf_path)
    assert sheets
    assert any("Bomba de riego" in text for text in notes)
    assert any("Bomba de riego" in sheet.title or "Bomba de riego" in sheet.guidance for sheet in sheets)

    import conversion

    assert not hasattr(conversion, "REFINED")
    output = tmp_path / "export.docx"
    build_refined(sheets, notes, output, pdf_path.name, meta)
    exported = Document(output)
    all_text = "\n".join(p.text for p in exported.paragraphs)
    all_text += "\n" + "\n".join(
        cell.text for table in exported.tables for row in table.rows for cell in row.cells
    )
    assert "Bomba de riego" in all_text


def test_word_parser_preserves_arbitrary_table_titles(tmp_path):
    from conversion import legacy_word

    path = tmp_path / "inspeccion.docx"
    doc = Document()
    doc.add_heading("Bomba de riego", level=1)
    doc.add_paragraph("Revisar válvulas y presión")
    table = doc.add_table(rows=2, cols=1)
    table.cell(0, 0).text = "Sala norte"
    table.cell(1, 0).text = "Control de caudal"
    doc.save(path)

    sheets, notes, _ = legacy_word(path, Document(path))
    assert sheets
    assert any("Bomba de riego" in text for text in notes)
