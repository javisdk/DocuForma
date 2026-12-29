"""Contratos de entrada y política HTTP de la aplicación de escritorio."""

import math
import re
import secrets
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from flask import abort, jsonify, request, session
from werkzeug.exceptions import HTTPException

MESSAGES = {
    400: "Comprueba los datos enviados y vuelve a intentarlo.",
    403: "Abre la aplicación desde su dirección local para continuar.",
    404: "No encontramos el recurso. Puede que el trabajo haya caducado.",
    405: "Esta acción no está disponible.",
    409: "La operación está en curso o el trabajo ha cambiado. Actualiza su estado.",
    413: "La carga supera el límite permitido. Elige menos archivos o reduce su tamaño.",
    415: "Formato no compatible. Comprueba el tipo de archivo o de solicitud.",
    429: "Hay varias tareas en curso. Espera un momento y vuelve a intentarlo.",
    500: "No se pudo completar la operación. Vuelve a intentarlo.",
}
MAX_IMAGE = 48 * 1024**2
MAX_DOCUMENT = 256 * 1024**2
MAX_PHOTOS = 2000


class InvalidInput(ValueError):
    """Mensaje controlado que se puede mostrar al usuario."""


def install(app):
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        SESSION_COOKIE_NAME="docuforma_session",
        SESSION_COOKIE_SAMESITE="Strict",
        SESSION_COOKIE_HTTPONLY=True,
        MAX_CONTENT_LENGTH=1024**3,
        MAX_FORM_PARTS=MAX_PHOTOS + 10,
        MAX_FORM_MEMORY_SIZE=2 * 1024**2,
    )

    @app.before_request
    def local_only():
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", request.host):
            abort(403)
        if request.remote_addr not in ("127.0.0.1", "::1", None):
            abort(403)
        if request.headers.get("Origin", request.host_url.rstrip("/")) != request.host_url.rstrip("/"):
            abort(403)
        # Se puede abrir el inicio desde un enlace externo. Las API exigen el mismo origen.
        landing = (
            request.endpoint == "index"
            and request.method == "GET"
            and request.headers.get("Sec-Fetch-Mode") == "navigate"
        )
        if not landing and request.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            abort(403)
        if request.endpoint == "static":
            return
        if request.endpoint == "index":
            session.setdefault("owner", secrets.token_hex(16))
        if request.is_json or request.path == "/mcp":
            request.max_content_length = 2 * 1024**2
        if request.endpoint in {"upload_photo", "test_training_photo"}:
            request.max_content_length = MAX_IMAGE + 65536
        if request.endpoint and request.endpoint != "static":
            allowed = {
                "training_state": {"offset", "limit", "filter", "q", "brief"},
                "get_photo": {"full"},
                "training_photo": {"full"},
                "get_telemetry": {"engine"},
            }.get(request.endpoint, set())
            if set(request.args) - allowed or any(len(v) != 1 for _, v in request.args.lists()):
                abort(400)
            if request.args.get("full", "0") not in {"0", "1"}:
                abort(400)

    @app.after_request
    def headers(response):
        response.headers.update(
            {
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Cache-Control": "no-cache" if request.endpoint == "static" else "no-store",
            }
        )
        return response

    @app.errorhandler(Exception)
    def failure(error):
        if isinstance(error, InvalidInput):
            return jsonify(error=str(error)), 400
        if isinstance(error, HTTPException):
            status = error.code
        elif isinstance(error, KeyError):
            status = 404
        elif isinstance(error, (ValueError, OverflowError, RecursionError)):
            status = 400
        else:
            status = 500
            app.logger.error("Fallo en %s (%s)", request.endpoint, type(error).__name__)
        response = jsonify(error=MESSAGES.get(status, MESSAGES[500]))
        if status == 429:
            response.headers["Retry-After"] = "5"
        if status == 405:
            response.headers["Allow"] = ", ".join(error.valid_methods or [])
        return response, status


def fields(data, allowed):
    if not isinstance(data, dict) or data.keys() - set(allowed):
        raise InvalidInput("Hay datos desconocidos o con formato incorrecto.")
    return data


def body(*allowed):
    return fields(request.get_json(), allowed)


def form_fields(names, files):
    if request.mimetype != "multipart/form-data":
        abort(415)
    for group, allowed in ((request.form, names), (request.files, files)):
        if set(group) - set(allowed) or any(len(v) > 1 and k != "photos" for k, v in group.lists()):
            abort(400)
    if len(request.files.getlist("photos")) > MAX_PHOTOS:
        abort(413)


def string(value, limit=256):
    if (
        not isinstance(value, str)
        or len(value) > limit
        or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", value)
    ):
        raise InvalidInput(f"Comprueba los textos introducidos. El límite es de {limit} caracteres.")
    return value.strip()


def flag(value):
    if type(value) is not bool:
        raise InvalidInput("Comprueba las opciones seleccionadas.")
    return value


def number(value, low, high, *, integer=True):
    if (
        isinstance(value, str)
        and len(value) <= 24
        and re.fullmatch(r"[0-9]+" if integer else r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)", value)
    ):
        value = int(value) if integer else float(value)
    if (
        type(value) not in ((int,) if integer else (int, float))
        or not low <= value <= high
        or not math.isfinite(value)
    ):
        raise InvalidInput(f"Introduce un valor entre {low} y {high}.")
    return value


def training_options(data):
    resolution = number(data.get("resolution", 336), 224, 448)
    if resolution not in {224, 336, 448}:
        raise InvalidInput("Elige una resolución de 224, 336 o 448 píxeles.")
    return resolution, number(data.get("epochs", 80), 10, 300), number(data.get("threads", 6), 1, 12)


def filename(upload, limit=MAX_IMAGE):
    name = Path(string(upload.filename, 1024).replace("\\", "/")).name
    if not name or len(name.encode()) > 220 or "\n" in name or "\r" in name:
        raise InvalidInput("Usa un nombre de archivo más corto y sin saltos de línea.")
    size = upload.stream.seek(0, 2)
    upload.stream.seek(0)
    if not size:
        raise InvalidInput("El archivo está vacío. Elige otro.")
    if size > limit:
        raise InvalidInput(f"El archivo supera el límite de {limit // 1024**2} MB.")
    return name


def document_check(path):
    suffix = path.suffix.lower()
    with path.open("rb") as stream:
        magic = stream.read(1024)
    if suffix in {".docx", ".pptx", ".odt", ".odp"}:
        try:
            with ZipFile(path) as archive:
                parts = archive.infolist()
                if len(parts) > 10000 or sum(p.file_size for p in parts) > 512 * 1024**2:
                    abort(413)
                root = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml"}.get(
                    suffix, "content.xml"
                )
                if root in archive.namelist() and not any(
                    p.flag_bits & 1 or p.filename.lower().endswith("vbaproject.bin") for p in parts
                ):
                    return
        except BadZipFile as error:
            raise InvalidInput("El documento está dañado. Vuelve a guardarlo con Office.") from error
    elif suffix == ".pdf":
        if b"%PDF-" in magic:
            return
    elif suffix in {".doc", ".ppt", ".rtf"}:
        if magic.startswith((b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", b"{\\rtf")):
            return
    else:
        from clasificar_fotos import read_photo

        try:
            read_photo(path)
        except (OSError, ValueError) as error:
            raise InvalidInput("No se pudo abrir la imagen. Prueba con un JPEG o PNG.") from error
        return
    raise InvalidInput("Comprueba el formato del documento y quita las macros o la contraseña.")
