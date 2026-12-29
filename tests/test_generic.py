from pathlib import Path
import sys
import tempfile
import unittest
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "motor")]


class GenericTests(unittest.TestCase):
    def test_markers(self):
        from conversion import convert, collect_slots

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.docx"
            out = Path(tmp) / "out.docx"
            doc = Document()
            doc.add_paragraph("Referencia: {{Árbol}}")
            doc.add_table(rows=1, cols=1).cell(0, 0).text = "{{海}}"
            doc.save(src)
            convert(src, out, "auto")
            parsed = Document(out)
            self.assertEqual([s.title for s in collect_slots(parsed)], ["Árbol", "海"])
            self.assertIn("Referencia:", parsed.paragraphs[0].text)

    def test_pdf_fields_keep_surrounding_text(self):
        import pymupdf
        from conversion import convert, collect_slots

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "entrada.pdf"
            out = Path(tmp) / "salida.docx"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((32, 42), "Muestra 17: {{Nube}}")
                page.insert_text((32, 100), "{{Lago}}")
                pdf.save(src)
            convert(src, out, "auto")
            doc = Document(out)
            self.assertEqual([s.label for s in collect_slots(doc)], ["Nube", "Lago"])
            self.assertIn("Muestra 17:", " ".join(p.text for p in doc.paragraphs))

    def test_training_prompt_is_generic(self):
        from aprendizaje_decision import PROMPT

        self.assertNotIn("equipment", PROMPT.lower())

    def test_generic_labels(self):
        from catalogo_capturas import class_label

        self.assertEqual(class_label("Pétalo violeta"), "Pétalo violeta")
        self.assertEqual(class_label("C++ — nivel 1"), "C++ — nivel 1")

    def test_download_sources(self):
        from descargar_modelos import ENGINES

        for name in ["decider-2b", "decider-4b"]:
            self.assertIn("GGUF", ENGINES[name]["repo"])
            self.assertEqual(set(ENGINES[name]["files"]), set(ENGINES[name]["hashes"]))

    def test_no_fixed_domain(self):
        from catalogo_capturas import key
        from decision_texto import analyze_paths_only
        from types import SimpleNamespace
        self.assertNotEqual(key("C++"), key("C#"))
        photos = {"a": (Path("Pétalo.jpg"), "a"), "b": (Path("Otro.jpg"), "b")}
        result, _ = analyze_paths_only(photos, [SimpleNamespace(label="Pétalo")], {"a": {}, "b": {}})
        self.assertEqual(result["a"]["exact_label"], "Pétalo")
        self.assertEqual(result["b"]["decision"], "MISTRAL_COMPLETO")
