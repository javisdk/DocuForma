"""Importación de documentos sin plantilla preinstalada."""

from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pymupdf as fitz
from docx import Document
from docx.shared import Cm
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "motor"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
from clasificar_fotos import EXTENSIONS, collect_slots, insert_picture, read_photo  # noqa: E402
from catalogo_capturas import class_label  # noqa: E402


WORD_EXTENSIONS = {".doc", ".docx", ".odt", ".rtf"}
SLIDE_EXTENSIONS = {".ppt", ".pptx", ".odp"}
DOCUMENT_EXTENSIONS = WORD_EXTENSIONS | SLIDE_EXTENSIONS | EXTENSIONS | {".pdf"}


class ConversionError(ValueError):
    """Explicación preparada para quien ha subido el documento."""


@dataclass
class Sheet:
    zone: str
    topic: str
    title: str
    guidance: str = ""
    details: list = field(default_factory=list)
    photos: list = field(default_factory=list)


def _extract_metadata(texts, fallback_name):
    return Path(fallback_name).stem, ""


MARKER = re.compile(r"\{\{([^{}]+)\}\}")


def word_photos(element, doc):
    relations = doc.part.related_parts
    return [
        relations[link].blob
        for link in element.xpath(".//a:blip/@r:embed")
        if link in relations and relations[link].content_type.startswith("image/")
    ]


def unique_cells(row):
    seen = set()
    for cell in row.cells:
        if cell._tc not in seen:
            seen.add(cell._tc)
            yield cell


def legacy_word(path, doc):
    from clasificar_fotos import iter_paragraphs

    notes = []
    sheets = []
    title = path.stem
    for p, _, _ in iter_paragraphs(doc):
        text = p.text.strip()
        if text:
            notes.append(text)
            title = text
        images = word_photos(p._p, doc)
        if images or (text and p.style and p.style.name.startswith("Heading")):
            sheets.append(Sheet("", "", title, photos=[[b] for b in images]))
    if not sheets:
        sheets = [Sheet("", "", line) for line in notes]
    return sheets, notes, None


def page_image(page, clip=None):
    rect = clip if clip is not None else page.rect
    scale = min(2, 2200 / max(rect.width, rect.height))
    return page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False).tobytes("png")


def ocr_page(blob):
    if not shutil.which("tesseract"):
        return []
    for languages in ("spa+eng", None):
        args = ["tesseract", "stdin", "stdout"]
        if languages:
            args += ["-l", languages]
        try:
            result = subprocess.run(args, input=blob, capture_output=True, timeout=45)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode == 0:
            return [
                (line.strip(), 10, j)
                for j, line in enumerate(result.stdout.decode("utf-8", errors="replace").splitlines())
                if line.strip()
            ]
    return []


def pdf_source(path, source_name=None, keep_page_image=False):
    with fitz.open(path) as pdf:
        if len(pdf) > 400:
            raise ConversionError("El PDF supera las 400 páginas. Divídelo en archivos más pequeños.")
        if pdf.needs_pass:
            raise ConversionError(
                "El PDF está protegido. Guarda una copia sin contraseña y vuelve a intentarlo."
            )
        pages = []
        raw_texts = []
        for i, page in enumerate(pdf):
            lines = []
            for block in page.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES, sort=True
            )["blocks"]:
                for line in block.get("lines", []):
                    spans = line["spans"]
                    value = " ".join(span["text"].strip() for span in spans if span["text"].strip())
                    if value:
                        lines.append((value, max(s["size"] for s in spans), line["bbox"][1]))
            images = []
            for info in [] if keep_page_image else page.get_image_info(xrefs=True):
                x0, y0, x1, y1 = info["bbox"]
                cover = (x1 - x0) * (y1 - y0) / (page.rect.width * page.rect.height)
                if cover < 0.035:
                    continue
                extracted = pdf.extract_image(info["xref"]) if info["xref"] else None
                if extracted and not extracted.get("smask"):
                    blob = extracted["image"]
                else:
                    clip = (fitz.Rect(info["bbox"]) * page.rotation_matrix) & page.rect
                    if clip.is_empty:
                        continue
                    blob = page_image(page, clip)
                images.append((y0, cover, blob))
            frames = []
            if keep_page_image:
                images = [(0, 0.87, page_image(page))]
                frames = []
            if not lines:
                rendered = images[0][2] if keep_page_image else page_image(page)
                lines = ocr_page(rendered)
                if not any(0.035 <= cover < 0.88 for _, cover, _ in images):
                    images = [(0, 0.87, rendered)]
            elif images and not frames and all(cover >= 0.88 for _, cover, _ in images):
                images = [(0, 0.87, page_image(page))]
            if i < 2:
                raw_texts.extend(x[0] for x in lines)
            pages.append((lines, sorted(images, key=lambda x: x[0]), page.rect.height, frames))
    source_name = source_name or path.name
    meta = _extract_metadata(raw_texts, source_name)
    repeated = Counter(line for lines, _, _, _ in pages for line in {x[0] for x in lines})
    sheets, notes = [], []
    zone = topic = ""
    for i, (lines, images, height, _) in enumerate(pages, 1):
        notes.append(f"Página de origen {i}\n" + "\n".join(x[0] for x in lines))
        useful = [
            (s, size, y)
            for s, size, y in lines
            if not re.fullmatch(r"(?:página\s+)?\d+(?:\s*de\s*\d+)?", s, re.I)
            and not (repeated[s] >= max(3, len(pages) * 0.5) and (y < 65 or y > height - 65))
            and not s.startswith(("Mistral ·", "Grupo de la ficha:", "Contexto de carpeta"))
        ]
        real_images = [(y, blob) for y, cover, blob in images if cover < 0.88]
        markers = [m.strip() for line, _, _ in lines for m in MARKER.findall(line) if m.strip()]
        if markers:
            context = "\n".join(text for line, _, _ in lines if (text := MARKER.sub("", line).strip()))
            for j, label in enumerate(markers):
                photos = [[real_images[j][1]]] if j < len(real_images) else []
                if j == len(markers) - 1 and photos:
                    photos[0].extend(blob for _, blob in real_images[j + 1 :])
                sheets.append(Sheet("", "", label, context if j == 0 else "", photos=photos))
            continue
        headings = useful
        if len(useful) > 1 and not real_images:
            sizes = sorted(x[1] for x in useful)
            titles = [j for j, (_, size, _) in enumerate(useful) if size > sizes[0] * 1.12]
            if not titles and all(len(line) < 100 for line, _, _ in useful):
                titles = list(range(len(useful)))
            if titles:
                if titles[0] != 0:
                    titles.insert(0, 0)
                for j, k in zip(titles, titles[1:] + [len(useful)]):
                    sheets.append(Sheet("", "", useful[j][0], "\n".join(x[0] for x in useful[j + 1 : k])))
                continue
        if not headings:
            sheets.append(
                Sheet(
                    zone,
                    topic,
                    f"{Path(source_name).stem} · Página {i}",
                    details=[""] * max(1, len(real_images)),
                    photos=[[blob] for _, blob in real_images],
                )
            )
            continue
        top = sorted(headings[:8], key=lambda x: (-x[1], x[2]))[0]
        if len(headings) > 1 and top[1] > sorted([x[1] for x in headings], reverse=True)[1] * 1.12:
            topic = top[0]
        caption_options = [
            x
            for x in headings
            if x[0] != topic and 4 <= len(x[0]) <= 120 and x[0].isupper() and y_before(x[2], real_images)
        ]
        title = caption_options[0][0] if caption_options else top[0]
        guidance = "\n".join(s for s, _, _ in headings if s not in {title, topic})[:420].rstrip()
        details = [""] * max(1, len(real_images))
        for j, (y, _) in enumerate(real_images):
            earlier = [s for s, _, pos in headings if s not in {title, topic} and 0 <= y - pos <= 55]
            if earlier:
                details[j] = earlier[-1]
        sheets.append(Sheet(zone, topic, title, guidance, details, [[blob] for _, blob in real_images]))
    if not sheets:
        raise ConversionError("No se pudieron inferir fichas del PDF. Usa una versión con texto reconocible.")
    return sheets, notes, meta


def y_before(y, images):
    return not images or y < images[0][0]


def build_refined(sheets, notes, output, source_name, meta=None):
    doc = Document()
    preserved = {}
    for sheet in sheets:
        title = sheet.title.strip() or Path(source_name).stem
        doc.add_heading(title, level=1)
        if sheet.guidance:
            doc.add_paragraph(sheet.guidance)
        for j in range(max(1, len(sheet.details), len(sheet.photos))):
            detail = sheet.details[j] if j < len(sheet.details) else ""
            label = class_label(title, detail).replace("{", "(").replace("}", ")")
            if detail:
                doc.add_paragraph(detail)
            doc.add_paragraph("{{" + label + "}}")
            preserved[len(preserved) + 1] = sheet.photos[j] if j < len(sheet.photos) else []
    if not preserved:
        raise ConversionError("No se detectaron elementos. Añade {{Título}} donde quieras colocar cada imagen.")
    doc.save(output)
    return preserved


def prepare_word(doc, source):
    from clasificar_fotos import iter_paragraphs

    paragraphs = [p for p, _, _ in iter_paragraphs(doc)]
    explicit = any(MARKER.search(p.text) for p in paragraphs)
    if explicit:
        for p in paragraphs:
            if not MARKER.search(p.text):
                continue
            for part in re.split(r"(\{\{[^{}]+\}\})", p.text):
                if not part.strip():
                    continue
                match = MARKER.fullmatch(part)
                if match:
                    p.insert_paragraph_before(match[1].strip(), style="Caption")
                    p.insert_paragraph_before(part)
                else:
                    p.insert_paragraph_before(part, style=p.style)
            p._p.getparent().remove(p._p)
        return {}
    if collect_slots(doc):
        return {}
    preserved = {}
    title = source.stem
    for p in paragraphs:
        if p.text.strip():
            title = p.text.strip()
        images = word_photos(p._p, doc)
        if images:
            for drawing in p._p.xpath(".//w:drawing"):
                drawing.getparent().remove(drawing)
            label = title.replace("{", "(").replace("}", ")")
            for blob in images:
                p.insert_paragraph_before("{{" + label + "}}")
                preserved[len(preserved) + 1] = [blob]
    if not preserved:
        headings = [p for p in paragraphs if p.text.strip() and p.style and p.style.name.startswith("Heading")]
        for p in headings or [q for q in paragraphs if q.text.strip()]:
            title = p.text.strip().replace("{", "(").replace("}", ")")
            slot = p.insert_paragraph_before("{{" + title + "}}")
            p._p.addnext(slot._p)
    if not collect_slots(doc):
        raise ConversionError("Introduce al menos un título o un marcador {{Título}}.")
    return preserved


def office_pdf(source, folder):
    soffice = shutil.which("soffice")
    if not soffice:
        raise ConversionError("Hace falta LibreOffice para abrir este formato.")
    try:
        subprocess.run(
            [
                soffice,
                f"-env:UserInstallation={(folder / 'profile').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(folder),
                str(source.resolve()),
            ],
            capture_output=True,
            check=True,
            timeout=180,
        )
    except (subprocess.SubprocessError, OSError) as error:
        raise ConversionError(
            "LibreOffice no pudo abrir el documento. Guarda una copia en PDF y vuelve a intentarlo."
        ) from error
    pdf = folder / (source.stem + ".pdf")
    if not pdf.is_file():
        raise ConversionError(
            "LibreOffice no pudo abrir el documento. Guarda una copia en PDF y vuelve a intentarlo."
        )
    return pdf


def image_source(path):
    sheets, notes, raw_texts = [], [], []
    with Image.open(path) as image:
        count = image.n_frames if image.format == "TIFF" else 1
        if count > 400:
            raise ConversionError("Divide la imagen en archivos de hasta 400 páginas.")
        for index in range(count):
            image.seek(index)
            if image.width * image.height > 100_000_000:
                raise ConversionError(f"La página {index + 1} supera los 100 megapíxeles.")
            frame = ImageOps.exif_transpose(image)
            frame.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
            with BytesIO() as data:
                frame.save(data, format="PNG")
                blob = data.getvalue()
            lines = [text for text, _, _ in ocr_page(blob)]
            raw_texts.extend(lines)
            title = lines[0][:180] if lines else path.stem
            detail = f"Página {index + 1}" if count > 1 else ""
            sheets.append(
                Sheet("Documento de origen", "Imágenes", title, "\n".join(lines[1:8])[:800], [detail], [[blob]])
            )
            if lines:
                notes.append("\n".join(lines))
    return sheets, notes, _extract_metadata(raw_texts, path.name)


def convert(source, output, mode):
    extension = source.suffix.lower()
    if extension == ".docx":
        original = Document(source)
        preserved = prepare_word(original, source)
        original.save(output)
        return preserved
    elif extension == ".pdf":
        sheets, notes, meta = pdf_source(source)
    elif extension in EXTENSIONS:
        sheets, notes, meta = image_source(source)
    elif extension in DOCUMENT_EXTENSIONS:
        with tempfile.TemporaryDirectory(prefix="docuforma-office-") as directory:
            sheets, notes, meta = pdf_source(
                office_pdf(source, Path(directory)),
                source.name,
                keep_page_image=extension in SLIDE_EXTENSIONS,
            )
    else:
        raise ConversionError(f"Formato de documento no compatible: {source.suffix}")
    return build_refined(sheets, notes, output, source.name, meta=meta)


def restore_converted(template, output, preserved):
    doc = Document(template)
    slots = collect_slots(doc)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "origen.jpg"
        for slot in slots:
            inserted = False
            for blob in preserved.get(slot.number, []):
                try:
                    image = read_photo(BytesIO(blob))
                except (OSError, ValueError, Image.DecompressionBombError):
                    doc.add_paragraph(f"No se pudo recuperar una imagen del recuadro {slot.number}.")
                    continue
                image.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
                image.save(path, quality=94)
                if not inserted:
                    insert_picture(slot, path)
                    inserted = True
                else:
                    doc.add_paragraph(f"Imagen de origen del recuadro {slot.number}")
                    doc.add_picture(path, width=Cm(12))
        doc.save(output)
