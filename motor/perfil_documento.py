"""Compara cada foto con la etiqueta visible de cada recuadro."""

from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

import numpy as np

from rellenar_probables import make_pdf

# Opciones antiguas de CLI, aceptadas para mantener compatibilidad.
GROUP_WEIGHT = 0.0
EQUIPMENT_WEIGHT = 0.0


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def read_pdf_pages(path):
    raw = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True, timeout=60)
    pages = [page.strip() for page in raw.split("\f")]
    if pages and not pages[-1]:
        pages.pop()
    if not any(pages):
        raise ValueError(f"El PDF carece de texto extraíble: {path}")
    return pages


def document_pages(template, reference, slots):
    if reference:
        pages = read_pdf_pages(reference)
    else:
        with tempfile.TemporaryDirectory(prefix="docuforma-analisis-") as directory:
            copy = Path(directory) / "plantilla.docx"
            copy.write_bytes(template.read_bytes())
            make_pdf(copy)
            pages = read_pdf_pages(copy.with_suffix(".pdf"))
    page_data = [{"pagina": i, "texto_extraido": text, "recuadros": []} for i, text in enumerate(pages, 1)]
    # For editable templates the markers are the most reliable page anchors.
    counts = [len(re.findall(r"(?m)^\s*Inserta la fotografía aquí\s*$", text)) for text in pages]
    if sum(counts) != len(slots) and reference:
        counts = [text.count("Texto de clasificación:") for text in pages]
    if sum(counts) != len(slots):
        raise ValueError("El PDF y el Word deben tener los mismos recuadros, en el mismo orden.")
    cursor = 0
    for page, count in zip(page_data, counts, strict=True):
        search = f" {normalized(page['texto_extraido'])} "
        for slot in slots[cursor : cursor + count]:
            if f" {normalized(slot.label)} " not in search:
                raise ValueError(f"No se encontró la etiqueta {slot.label} en la página {page['pagina']}.")
            page["recuadros"].append(slot.number)
        cursor += count
    return page_data


class DocumentProfile:
    def __init__(self, slots):
        self.labels = [slot.label for slot in slots]
        self.fields = [[{"campo": "etiqueta", "texto": label, "peso": 1.0}] for label in self.labels]

    def encode(self, embed_text):
        unique = list(dict.fromkeys(self.labels))
        vectors = dict(zip(unique, embed_text(unique), strict=True))
        return np.stack([vectors[label] for label in self.labels])

    def classify(self, vector, score, group_weight=GROUP_WEIGHT, equipment_weight=EQUIPMENT_WEIGHT):
        ranked = np.argsort(-score, kind="stable")[:2]
        return score, {
            "etiquetas_preferidas": [
                {"etiqueta": self.labels[i], "similitud": round(float(score[i]), 6)} for i in ranked
            ]
        }
