#!/usr/bin/env python3
"""Lectura de plantillas Word editables, preparación de imágenes e inserción de fotografías."""

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image, ImageOps

from catalogo_capturas import canonical_info, class_label, compact_fields

MOTOR_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MOTOR_DIR.parent
AUTO = PROJECT_ROOT / "datos"
MODEL = PROJECT_ROOT / "modelos" / "decider-4b"
DEFAULT_IMAGES = PROJECT_ROOT / "datos" / "fotos_proyecto"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".avif", ".jfif", ".ico"}


def read_photo(source):
    """Devuelve una imagen RGB orientada según EXIF y con fondo blanco."""
    with Image.open(source) as image:
        if image.width * image.height > 100_000_000:
            raise OSError("La imagen supera los 100 megapíxeles.")
        oriented = ImageOps.exif_transpose(image)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return oriented.convert("RGB")


def encode_photo(path, area_edge):
    image = read_photo(path)
    if image.width * image.height > area_edge * area_edge:
        factor = area_edge / math.sqrt(image.width * image.height)
        image = image.resize(
            (max(1, round(image.width * factor)), max(1, round(image.height * factor))),
            Image.Resampling.LANCZOS,
        )
    output = BytesIO()
    image.save(output, "JPEG", quality=94)
    return output.getvalue()


@dataclass
class Slot:
    number: int
    zone: str
    topic: str
    title: str
    guidance: str
    detail: str
    paragraph: Paragraph
    height: float
    width: float

    @property
    def label(self):
        return class_label(self.title, self.detail)


def iter_paragraphs(container, width=None, height=None):
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            yield block, width, height
        elif isinstance(block, Table):
            seen = set()
            for row in block.rows:
                for cell in row.cells:
                    if cell._tc in seen:
                        continue
                    seen.add(cell._tc)
                    yield from iter_paragraphs(cell, cell.width or width, row.height)


def collect_slots(doc):
    import re

    result = []
    section = doc.sections[0]
    width = (
        (section.page_width or Cm(21)) - (section.left_margin or Cm(2.5)) - (section.right_margin or Cm(2.5))
    )
    heading = ""
    for p, w, h in iter_paragraphs(doc):
        if p.style and p.style.name.startswith("Heading"):
            heading = p.text.strip()
        match = re.fullmatch(r"\s*\{\{([^{}]+)\}\}\s*", p.text)
        if match and match[1].strip():
            result.append(
                Slot(
                    len(result) + 1,
                    "",
                    heading,
                    match[1].strip(),
                    "",
                    "",
                    p,
                    (h or Cm(9)) / 360000,
                    (w or width) / 360000,
                )
            )
    if result:
        return result
    fields = {}
    slots = []
    for element in doc.element.body:
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, doc)
            name = paragraph.style.name
            if name == "CAD Zona":
                fields.clear()
            fields[name] = paragraph.text.strip()
        elif element.tag.endswith("}tbl"):
            table = Table(element, doc)
            seen_cells = set()
            pending_details = {}
            pending_labels = {}
            for row in table.rows:
                for column, cell in enumerate(row.cells, row.grid_cols_before):
                    if cell._tc in seen_cells:
                        continue
                    seen_cells.add(cell._tc)
                    details = pending_details.get(column, [])
                    for paragraph in cell.paragraphs:
                        if paragraph.style.name == "CAD Etiqueta":
                            pending_labels[column] = paragraph.text.strip()
                        if paragraph.style.name == "CAD Ranura":
                            caption = paragraph.text.strip()
                            if caption:
                                details = [caption]
                                pending_details[column] = details
                        if paragraph.text.strip().casefold() == "inserta la fotografía aquí":
                            zone = fields.get("CAD Zona", "")
                            topic = fields.get("CAD Tema", "")
                            label = pending_labels.pop(column, "")
                            title = label or fields.get("CAD Captura")
                            if not title:
                                continue
                            detail = "" if label else " ".join(details)
                            guidance = "" if label else fields.get("CAD Pauta", "")
                            if not label:
                                title, detail, guidance = compact_fields(title, detail, guidance)
                            canon = canonical_info(title, detail)
                            if canon:
                                if not zone:
                                    zone = canon["zone"]
                                if not topic:
                                    topic = canon["topic"]
                                if not guidance:
                                    guidance = canon["guidance"]
                            width = cell.width or table.columns[0].width or Cm(17)
                            height = row.height or Cm(8)
                            slots.append(
                                Slot(
                                    len(slots) + 1,
                                    zone,
                                    topic,
                                    title,
                                    guidance,
                                    detail,
                                    paragraph,
                                    height.cm,
                                    width.cm,
                                )
                            )
                            pending_details.pop(column, None)
                            details = []
    return slots


def insert_picture(slot, path, mask=False, classification_text=None):
    image = read_photo(path)
    image.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
    if mask:
        image = Image.new("RGB", image.size, "#dce6e2")
    # Mantén la foto completa y su proporción; el espacio que sobra se reparte
    # alrededor para que también queden bien las fotos verticales y las apaisadas.
    width_inset = min(0.65, max(0.2, slot.width * 0.04))
    height_inset = min(0.8, max(0.25, slot.height * 0.05))
    caption_space = 0.9 if classification_text else 0
    if slot.paragraph._p.xpath("preceding-sibling::w:p[w:pPr/w:pStyle]"):
        previous = slot.paragraph._p.getprevious()
        if previous is not None and Paragraph(previous, slot.paragraph._parent).style.name == "CAD Etiqueta":
            caption_space += 0.55
    max_width = max(0.5, slot.width - 2 * width_inset)
    max_height = max(0.5, slot.height - 2 * height_inset - caption_space)
    scale = min(max_width / image.width, max_height / image.height)
    picture_width = image.width * scale
    picture_height = image.height * scale
    stream = BytesIO()
    image.save(stream, "JPEG", quality=94, optimize=True)
    stream.seek(0)
    paragraph = slot.paragraph
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1
    shape = paragraph.add_run().add_picture(stream, width=Cm(picture_width), height=Cm(picture_height))
    shape._inline.docPr.set("descr", slot.title)
    if classification_text:
        caption = paragraph.insert_paragraph_before()
        paragraph._p.addnext(caption._p)
        caption.alignment = paragraph.alignment
        caption.paragraph_format.space_before = Pt(2)
        caption.paragraph_format.space_after = Pt(0)
        caption.paragraph_format.line_spacing = Pt(8)
        run = caption.add_run(classification_text)
        run.font.size = Pt(7)
        run.font.color.rgb = RGBColor.from_string("4B5563")
