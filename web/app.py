"""Loopback-only workflow for converting, classifying, training, MCP serving and exporting photo reports."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import os
from pathlib import Path
import json
import shutil
import subprocess
import sys
from functools import wraps
from threading import RLock, BoundedSemaphore, Thread, Event
from time import monotonic
from flask import session
from guard import (
    install,
    InvalidInput,
    body,
    fields,
    form_fields,
    flag,
    string,
    number,
    training_options,
    filename,
    document_check,
    MAX_DOCUMENT,
    MAX_PHOTOS,
    MAX_IMAGE,
)
from processes import (
    execute,
    exclusive_model_ram,
    progress_message,
    system_telemetry,
    test_classify_image_subprocess,
    train_adapter_subprocess,
)
import tempfile
from types import SimpleNamespace
from uuid import uuid4

import pymupdf
from flask import Flask, Response, abort, jsonify, request, send_file
from docx import Document
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from conversion import ConversionError, DOCUMENT_EXTENSIONS, ENGINE, convert, restore_converted
from clasificar_fotos import collect_slots, EXTENSIONS, read_photo
from rellenar_probables import make_pdf
from repartir_fotos import export
from fotos_unicas import visual_identities
from entrenar_mistral import (
    add_sample,
    add_samples,
    delete_sample,
    resolve_sample_image,
    update_sample,
)
from library import snapshot, public_sample, training_page
import training_clock
from mcp_server import TOOLS as MCP_TOOLS, PROMPTS as MCP_PROMPTS, SERVER_INFO as MCP_SERVER_INFO, get_mcp_logs, handle_mcp_rpc

app = Flask(__name__, static_folder="static")
install(app)
_workdir = tempfile.TemporaryDirectory(prefix="docuforma-web-")
WORK = Path(_workdir.name)
REGISTRY = RLock()
TRAIN_LOCK = RLock()
JOBS = {}
QUEUE = ThreadPoolExecutor(max_workers=1)
TRAIN_QUEUE = ThreadPoolExecutor(max_workers=1)

TRAINING_JOB = {
    "status": "idle",  # idle | running | done | error
    "message": "Listo para procesar datos de entrenamiento.",
    "last_result": None,
    "pending_retrain": False,
    "auto_params": None,
}
MCP_STATE = {
    "enabled": False,
}


def serialized(lock):
    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with lock:
                return func(*args, **kwargs)

        return wrapper

    return decorate


def limited(count):
    semaphore = BoundedSemaphore(count)

    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not semaphore.acquire(blocking=False):
                abort(429)
            try:
                return func(*args, **kwargs)
            finally:
                semaphore.release()

        return wrapper

    return decorate


@serialized(REGISTRY)
def expire_jobs():
    for key, job in list(JOBS.items()):
        if job["status"] in {"review", "exported", "error"} and monotonic() - job["touched"] > 86400:
            if job["lock"].acquire(blocking=False):
                try:
                    if (
                        job["status"] in {"review", "exported", "error"}
                        and monotonic() - job["touched"] > 86400
                    ):
                        shutil.rmtree(job["path"], ignore_errors=True)
                        del JOBS[key]
                finally:
                    job["lock"].release()


def cleanup_loop(stop):
    while not stop.wait(600):
        expire_jobs()


def job_for(key):
    with REGISTRY:
        job = JOBS.get(key)
        if not job or session.get("owner") != job["owner"]:
            abort(404)
        job["touched"] = monotonic()
        return job


def job_write(func):
    @wraps(func)
    def wrapper(key):
        with job_for(key)["lock"]:
            return func(key)

    return wrapper


def failure_message(error, fallback):
    app.logger.error("Tarea interrumpida (%s)", type(error).__name__)
    if isinstance(error, (InvalidInput, ConversionError)):
        return str(error)
    if isinstance(error, subprocess.TimeoutExpired):
        return "Se agotó el tiempo de proceso. Prueba con un lote más pequeño."
    if isinstance(error, FileNotFoundError):
        return "Falta un archivo necesario. Comprueba la plantilla y los motores instalados."
    return fallback


def add_image(job, path, original_name, relative_path=""):
    read_photo(path)
    key = uuid4().hex
    target = job["path"] / "imagenes" / (key + path.suffix.lower())
    shutil.move(path, target)
    job["photos"][key] = target
    job["names"][key] = original_name
    job.setdefault("paths", {})[key] = relative_path or original_name
    return key


def save_image(job, upload, relative_path=""):
    name = filename(upload)
    suffix = Path(name).suffix.lower()
    if suffix not in EXTENSIONS:
        raise InvalidInput(f"Formato de imagen no compatible: {upload.filename}")
    path = job["path"] / (uuid4().hex + suffix)
    upload.save(path)
    try:
        return add_image(job, path, name, relative_path=relative_path)
    except (OSError, Image.DecompressionBombError) as error:
        raise InvalidInput("No se pudo leer la imagen. Prueba con otro archivo.") from error
    finally:
        path.unlink(missing_ok=True)


def options(data):
    fields(
        data,
        {
            "resolution",
            "family",
            "equipment",
            "threads",
            "trained_weight",
            "name_weight",
            "decider_weight",
            "decider_top_k",
            "decider_profile",
            "use_trained",
            "dedupe",
            "pdf_protect",
            "chain",
            "auto_train",
            "train_epochs",
        },
    )
    resolution, _, raw_threads = training_options({**data, "epochs": data.get("train_epochs", 80)})
    flag(data.get("auto_train", False))
    family = number(data.get("family", 0.20), 0, 1, integer=False)
    equipment = number(data.get("equipment", 0.24), 0, 1, integer=False)
    trained_weight = number(data.get("trained_weight", 0.35), 0, 1, integer=False)
    name_weight = number(data.get("name_weight", 0.30), 0, 0.7, integer=False)
    decider_weight = number(data.get("decider_weight", 0.45), 0.30, 0.95, integer=False)
    decider_top_k = number(data.get("decider_top_k", 6), 4, 8)
    decider_profile = string(data.get("decider_profile", "equilibrado"))
    use_trained = flag(data.get("use_trained", True))
    dedupe = flag(data.get("dedupe", True))
    pdf_protect = flag(data.get("pdf_protect", True))
    if decider_profile not in {"rapido", "equilibrado", "exhaustivo"}:
        raise InvalidInput("Perfil de Decider desconocido.")
    chain = string(data.get("chain", "three"))
    if chain not in {"three", "family", "equipment", "exact"}:
        raise InvalidInput("Cadena desconocida.")
    return {
        "resolution": resolution,
        "family": family if chain in {"three", "family"} else 0.0,
        "equipment": equipment if chain in {"three", "equipment"} else 0.0,
        "threads": raw_threads,
        "trained_weight": trained_weight if use_trained else 0.0,
        "name_weight": name_weight,
        "decider_weight": decider_weight,
        "decider_top_k": decider_top_k,
        "decider_profile": decider_profile,
        # Filtro de fotos fijado en los valores por defecto (estricto + permitir vacíos).
        "decider_strictness": "estricto",
        "decider_allow_empty": True,
        "use_trained": use_trained,
        "dedupe": dedupe,
        "pdf_protect": pdf_protect,
        "chain": chain,
    }


def file_info(job, key):
    return {"id": key, "name": job["names"][key], "url": f"/api/jobs/{job['id']}/photos/{key}"}


def export_pdf(word, protect=True):
    make_pdf(word)
    if not protect:
        return
    pdf = word.with_suffix(".pdf")
    secured = pdf.with_name("protegido.pdf")
    with pymupdf.open(pdf) as document:
        document.save(
            secured,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=uuid4().hex,
            user_pw="",
            permissions=(
                pymupdf.PDF_PERM_PRINT
                | pymupdf.PDF_PERM_PRINT_HQ
                | pymupdf.PDF_PERM_COPY
                | pymupdf.PDF_PERM_ACCESSIBILITY
            ),
        )
    secured.replace(pdf)


DECIDER_ENGINES = {
    "decider": ("decider-4b", "Mistral + Decider XHigh", 5.1),
    "decider_low": ("decider-2b", "Mistral + Decider Low", 3.9),
}


def run_job(job, mode, action, settings):
    path = job["path"]

    def progress(line):
        message = progress_message(line)
        if message:
            job.update(message=message)

    try:
        job.update(status="running", message="Extrayendo fichas y preparando la plantilla…")
        preserved = convert(job["source"], path / "plantilla.docx", mode)
        if action == "convert":
            job.update(message="Conservando imágenes originales y generando Word y PDF…")
            restore_converted(path / "plantilla.docx", path / "resultado.docx", preserved)
            export_pdf(path / "resultado.docx", protect=settings["pdf_protect"])
            job.update(status="exported", message="Conversión lista.")
            return
        if not job["photos"] and job["use_embedded"]:
            for slot_number, blobs in preserved.items():
                for index, blob in enumerate(blobs, 1):
                    if len(job["photos"]) >= MAX_PHOTOS:
                        raise InvalidInput("El documento contiene demasiadas imágenes. Usa hasta 2.000 fotos.")
                    name = f"Origen - recuadro {slot_number}, imagen {index}.png"
                    with tempfile.NamedTemporaryFile(dir=path, suffix=".png", delete=False) as tmp:
                        staged = Path(tmp.name)
                        tmp.write(blob)
                    try:
                        read_photo(staged).save(staged, format="PNG")
                        add_image(job, staged, name)
                    except (OSError, ValueError, Image.DecompressionBombError):
                        job["skipped"].append(name)
                    finally:
                        staged.unlink(missing_ok=True)
        if not job["photos"]:
            raise InvalidInput(
                "No hay fotos legibles. Selecciona una carpeta de fotos o un documento con imágenes."
            )
        slots = collect_slots(Document(path / "plantilla.docx"))
        if not slots or len(slots) > 500 or len(job["photos"]) > MAX_PHOTOS:
            raise InvalidInput("Usa una plantilla con 1 a 500 recuadros y hasta 2000 fotografías.")
        manifest_path = path / "nombres.json"
        manifest = {
            str(p.resolve()): {
                "name": job["names"].get(k, p.name),
                "relative_path": job.get("paths", {}).get(k, job["names"].get(k, p.name)),
            }
            for k, p in job["photos"].items()
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        count = len(job["photos"])
        job.update(
            message=f"Comparando {count} {'foto' if count == 1 else 'fotos'} con {len(slots)} recuadros…"
        )
        engine_key = job.get("engine") if job.get("engine") in DECIDER_ENGINES else "decider"
        decider_model, decider_label, _ = DECIDER_ENGINES[engine_key]
        cmd = [
            sys.executable,
            str(ENGINE / "procesar_mistral.py"),
            "--plantilla",
            str(path / "plantilla.docx"),
            "--imagenes",
            str(path / "imagenes"),
            "--matriz",
            str(path / "matriz.npz"),
            "--nombres",
            str(manifest_path),
            "--resolucion",
            str(settings["resolution"]),
            "--hilos",
            str(settings["threads"]),
            "--peso-familia",
            str(settings["family"]),
            "--peso-equipo",
            str(settings["equipment"]),
            "--peso-entrenamiento",
            str(settings["trained_weight"]),
            "--peso-nombre",
            str(settings["name_weight"]),
        ]
        if not settings["use_trained"]:
            cmd.append("--sin-entrenamiento")
        with exclusive_model_ram():
            execute(cmd, kind="mistral", label="Mistral · análisis inicial")
            job.update(
                message=f"{decider_label} ({settings['decider_profile']}) está revisando fotos y descartando las ajenas…"
            )
            dcmd = [
                sys.executable,
                "-u",
                str(ENGINE / "decision_visual.py"),
                str(path / "plantilla.docx"),
                str(path / "matriz.npz"),
                str(settings["threads"]),
                "--modelo",
                decider_model,
                "--perfil",
                settings["decider_profile"],
                "--exigencia",
                "estricto",
                "--peso-decider",
                str(settings["decider_weight"]),
                "--top-k",
                str(settings["decider_top_k"]),
                "--nombres",
                str(manifest_path),
                "--peso-nombre",
                str(settings["name_weight"]),
            ]
            execute(dcmd, progress, kind="decider", label=decider_label)
        decider_summary = None
        text_summary = None
        validation_summary = None
        has_rejected_mask = False
        with np.load(path / "matriz.npz", allow_pickle=False) as data:
            lookup = {str(p.resolve()): key for key, p in job["photos"].items()}
            keys = [lookup[str(p)] for p in data["rutas"]]
            matrix = data["puntuaciones"]
            has_rejected_mask = "descartadas" in data
            rejected = data["descartadas"] if has_rejected_mask else np.zeros(matrix.shape, dtype=bool)
            if "resumen_decider" in data:
                try:
                    decider_summary = json.loads(str(data["resumen_decider"]))
                except (ValueError, json.JSONDecodeError):
                    decider_summary = None
            if "resumen_texto" in data:
                try:
                    text_summary = json.loads(str(data["resumen_texto"]))
                except (ValueError, json.JSONDecodeError):
                    text_summary = None
            if "resumen_validacion" in data:
                try:
                    validation_summary = json.loads(str(data["resumen_validacion"]))
                except (ValueError, json.JSONDecodeError):
                    validation_summary = None
        if (
            not keys
            or matrix.shape != (len(keys), len(slots))
            or rejected.shape != matrix.shape
            or not np.isfinite(matrix).all()
        ):
            raise InvalidInput("El clasificador produjo puntuaciones inválidas.")
        scored = {key: job["photos"][key] for key in keys}
        for key in list(job["photos"]):
            if key not in scored:
                job["skipped"].append(job["names"].pop(key))
                job["photos"].pop(key).unlink(missing_ok=True)
        identities = visual_identities(scored) if settings["dedupe"] else {k: k for k in scored}
        job["identities"] = identities
        job["settings"] = settings
        job["rejected"] = rejected
        job["decider_summary"] = decider_summary
        job["text_summary"] = text_summary
        job["validation_summary"] = validation_summary
        job["has_rejected_mask"] = has_rejected_mask
        allow_empty = True
        records = []
        for col, slot in enumerate(slots):
            seen = set()
            candidates = []
            col_scores = matrix[:, col]
            for index in np.argsort(-col_scores, kind="stable"):
                if bool(rejected[index, col]):
                    continue
                if allow_empty and float(col_scores[index]) <= 0.0:
                    continue
                key = keys[index]
                identity = identities[key]
                if identity in seen:
                    continue
                seen.add(identity)
                raw_score = float(col_scores[index])
                candidates.append(
                    {
                        **file_info(job, key),
                        "score": round(raw_score, 6),
                        "rank": len(candidates) + 1,
                        "identity": identity,
                    }
                )
                if len(candidates) >= 13 + len(slots):
                    break
            empty_reason = ""
            if not candidates and allow_empty:
                empty_reason = (
                    "Decider descartó las fotos del lote porque ninguna encaja con este recuadro."
                    if job.get("engine") in DECIDER_ENGINES
                    else "No se encontró una foto adecuada. Puedes añadir una o dejar este recuadro vacío."
                )
            records.append(
                {
                    "id": slot.number,
                    "title": slot.title,
                    "zone": slot.zone,
                    "topic": slot.topic,
                    "detail": slot.detail,
                    "guidance": slot.guidance,
                    "empty_reason": empty_reason,
                    "candidates": candidates,
                }
            )
        job.update(
            status="review", message="Recomendaciones listas.", slots=records, matrix=matrix, scored_keys=keys
        )
    except Exception as error:
        fallback = (
            "No se pudo preparar el informe. Comprueba el documento, las fotos y los motores instalados."
        )
        job.update(status="error", message=failure_message(error, fallback))
    finally:
        job["touched"] = monotonic()


@app.get("/")
def index():
    return app.send_static_file("index.html")


_create_job_limit = limited(2)


@app.post("/api/jobs")
@_create_job_limit
def create_job_default():
    return _create_job("decider")


@app.post("/api/jobs/decision", defaults={"engine": "decider"})
@app.post("/api/jobs/decision-low", defaults={"engine": "decider_low"})
@_create_job_limit
def create_job(engine):
    return _create_job(engine)


def _create_job(engine):
    form_fields({"action", "mode", "settings", "photo_paths", "local"}, {"photos", "document"})
    if request.form.get("local", "0") != "0":
        abort(400)
    with REGISTRY:
        expire_jobs()
        if (
            len(JOBS) >= 40
            or sum(j["status"] in {"queued", "running", "exporting"} for j in JOBS.values()) >= 6
        ):
            abort(429)
    action, mode = request.form.get("action", "classify"), request.form.get("mode", "auto")
    if action not in {"classify", "convert"} or mode not in {"auto", "actual", "antiguo"}:
        raise InvalidInput("Modo de trabajo desconocido.")
    raw_settings = json.loads(request.form.get("settings", "{}"))
    settings = options(raw_settings)
    key = uuid4().hex
    path = WORK / key
    job = dict(
        id=key,
        owner=session.setdefault("owner", uuid4().hex),
        touched=monotonic(),
        lock=RLock(),
        engine=engine,
        path=path,
        photos={},
        names={},
        paths={},
        identities={},
        skipped=[],
        use_embedded=False,
        settings=settings,
        status="queued",
        message="Preparando archivos…",
    )
    doc = request.files.get("document")
    (path / "imagenes").mkdir(parents=True)
    try:
        if doc and doc.filename:
            original = filename(doc, MAX_DOCUMENT)
            if Path(original).suffix.lower() not in DOCUMENT_EXTENSIONS:
                raise InvalidInput("El formato del documento no es compatible.")
            (path / "origen").mkdir()
            job["source"] = path / "origen" / original
            doc.save(job["source"])
            document_check(job["source"])
            job["use_embedded"] = not request.files.getlist("photos")
        else:
            if action == "convert":
                raise InvalidInput("Selecciona el documento que quieres convertir.")
            raise InvalidInput("Selecciona una plantilla para clasificar las fotos.")
        job["filename"] = job["source"].name
        if action == "classify":
            seen = set()
            rel_paths = json.loads(request.form.get("photo_paths", "[]"))
            uploads = request.files.getlist("photos")
            if not isinstance(rel_paths, list) or (rel_paths and len(rel_paths) != len(uploads)):
                raise InvalidInput("La lista de nombres no coincide con las fotos.")
            for idx, photo in enumerate(uploads):
                if not photo.filename or Path(photo.filename).suffix.lower() not in EXTENSIONS:
                    job["skipped"].append(Path(photo.filename or "Sin nombre").name[:220])
                    continue
                rel = string(rel_paths[idx] if rel_paths else photo.filename, 1024).replace("\\", "/")
                if Path(rel).is_absolute() or ".." in Path(rel).parts or not rel.isprintable():
                    raise InvalidInput("Usa nombres de foto relativos a la carpeta seleccionada.")
                digest = file_digest(photo.stream, "sha256").hexdigest()
                photo.seek(0)
                if digest not in seen or not settings["dedupe"]:
                    try:
                        save_image(job, photo, relative_path=rel)
                    except InvalidInput:
                        job["skipped"].append(Path(photo.filename).name[:220])
                    else:
                        seen.add(digest)
            if not job["photos"] and not job["use_embedded"]:
                raise InvalidInput("La carpeta no contiene fotos compatibles y legibles.")
        with REGISTRY:
            if (
                len(JOBS) >= 40
                or sum(j["status"] in {"queued", "running", "exporting"} for j in JOBS.values()) >= 6
            ):
                abort(429)
            JOBS[key] = job
            QUEUE.submit(run_job, job, mode, action, settings)
    except Exception:
        with REGISTRY:
            JOBS.pop(key, None)
        shutil.rmtree(path, ignore_errors=True)
        raise
    return jsonify(id=key), 202


@app.get("/api/system/telemetry")
def get_telemetry():
    eng = request.args.get("engine")
    if eng is not None and eng not in DECIDER_ENGINES:
        abort(400)
    max_ram = DECIDER_ENGINES[eng][2] if eng else None
    return jsonify(system_telemetry(model_max_gb=max_ram))


@app.get("/api/jobs/<key>")
def status(key):
    job = job_for(key).copy()
    eng = job.get("engine") if job.get("engine") in DECIDER_ENGINES else "decider"
    _, eng_label, max_ram = DECIDER_ENGINES[eng]
    result = {name: job[name] for name in ("id", "status", "message", "filename")}
    result["engine"] = eng
    result["engine_label"] = eng_label
    result["pdf_protect"] = job["settings"]["pdf_protect"]
    result["photo_count"] = len(job.get("photos") or {})
    if job["status"] in {"queued", "running", "exporting"}:
        result["telemetry"] = system_telemetry(model_max_gb=max_ram)
    if job["status"] == "review" or (job["status"] == "exported" and "slots" in job):
        result["export_error"] = job.get("export_error")
        result["learning"] = job.get("learning")
        result["slots"] = job["slots"]
        result["count"] = len(job["scored_keys"])
        result["skipped"] = job["skipped"]
        result["decider_summary"] = job.get("decider_summary")
        result["text_summary"] = job.get("text_summary")
        result["validation_summary"] = job.get("validation_summary")
    return jsonify(result)


@app.delete("/api/jobs/<key>")
@job_write
def discard_job(key):
    job = job_for(key)
    if job["status"] not in {"review", "exported", "error"}:
        abort(409)
    with REGISTRY:
        JOBS.pop(key)
    shutil.rmtree(job["path"])
    return jsonify(ok=True)


@app.get("/api/jobs/<key>/photos/<photo>")
def get_photo(key, photo):
    job = job_for(key)
    if photo not in job["photos"]:
        abort(404)
    full = request.args.get("full") == "1"
    flavor = "full" if full else "preview"
    cache = job["path"] / f"{photo}.{flavor}.jpg"
    if not cache.is_file():
        image = read_photo(job["photos"][photo])
        edge = 2200 if full else 720
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".jpg", delete=False) as tmp:
            image.save(tmp, "JPEG", quality=92 if full else 86)
            staging = Path(tmp.name)
        staging.replace(cache)
    return send_file(cache, mimetype="image/jpeg")


@app.post("/api/jobs/<key>/photos")
@job_write
def upload_photo(key):
    job = job_for(key)
    if job["status"] not in {"review", "exported"} or "slots" not in job:
        abort(409)
    form_fields(set(), {"photo"})
    upload = request.files.get("photo")
    if not upload:
        raise InvalidInput("Selecciona una foto.")
    if (
        len(job["photos"]) >= MAX_PHOTOS
        or sum(p.stat().st_size for p in job["photos"].values()) + (request.content_length or 0) > 1024**3
    ):
        abort(413)
    photo = save_image(job, upload)
    identity = photo
    if job["settings"]["dedupe"]:
        candidates = dict.fromkeys([*job["identities"], *job["photos"]])
        identity = visual_identities({key: job["photos"][key] for key in candidates})[photo]
    job["identities"][photo] = identity
    return jsonify(**file_info(job, photo), identity=identity)


def save_confirmations(job):
    """Solo decisiones humanas del último PDF completado. Los reintentos son idempotentes."""
    confirmed = job["last_confirmed"]
    if not confirmed:
        return {"status": "off", "count": 0}
    slots = {slot["id"]: slot for slot in job["slots"]}
    try:
        saved = add_samples([review_item(job, slots[sid], photo, "review") for sid, photo in confirmed])
        return {"status": "saved", "count": len(saved)}
    except Exception:
        app.logger.exception("No se pudieron guardar las fotos del informe")
        return {"status": "error", "count": 0}


@app.post("/api/jobs/<key>/retry-training")
@job_write
def retry_training(key):
    job = job_for(key)
    if job["status"] != "exported" or job.get("learning", {}).get("status") != "error":
        abort(409)
    job["learning"] = save_confirmations(job)
    return jsonify(job["learning"])


def render_job(job, picks, confirmed=()):
    try:
        root = job["path"]
        photos = {key: (path, "") for key, path in job["photos"].items()}
        dedupe = job.get("settings", {}).get("dedupe", True)
        identity = (
            visual_identities({key: photos[key][0] for _, key in picks})
            if dedupe
            else {key: key for _, key in picks}
        )
        if len(set(identity.values())) != len(picks):
            raise InvalidInput("Hay fotos iguales en más de un recuadro. Cambia una de ellas antes de generar.")
        export(
            SimpleNamespace(plantilla=root / "plantilla.docx", salida=root / "resultado.docx", mascara=None),
            photos,
            [{"recuadro": slot, "archivo": key} for slot, key in picks],
            identities=identity,
        )
        export_pdf(root / "resultado.docx", protect=job.get("settings", {}).get("pdf_protect", True))
        job["last_picks"] = picks
        job["last_confirmed"] = confirmed
        job["learning"] = save_confirmations(job)
        job.update(
            status="exported",
            message=f"Word y PDF listos. {len(picks)} de {len(job['slots'])} recuadros completados.",
        )
    except Exception as error:
        message = failure_message(
            error, "No se pudo exportar. Comprueba que LibreOffice esté disponible y vuelve a intentarlo."
        )
        job.update(status="review", message=message, export_error=message)


def review_selection(job, payload=None):
    if payload is None:
        payload = body("selection")
    data = payload.get("selection", {}) if isinstance(payload, dict) else None
    expected = {str(s["id"]) for s in job["slots"]}
    if (
        not isinstance(data, dict)
        or not data.keys() <= expected
        or any(not isinstance(key, str) or key not in job["photos"] for key in data.values())
    ):
        raise InvalidInput("La selección contiene recuadros o fotos desconocidos.")
    if len({job["identities"].get(photo, photo) for photo in data.values()}) != len(data):
        raise InvalidInput("Cada recuadro debe tener una foto diferente.")
    return data


@app.post("/api/jobs/<key>/suggest")
@job_write
def suggest(key):
    job = job_for(key)
    if job["status"] not in {"review", "exported"} or "slots" not in job:
        abort(409)
    selection = review_selection(job)
    return jsonify(picks=_compute_suggestions(job, selection))


@app.post("/api/jobs/<key>/export")
@job_write
def start_export(key):
    job = job_for(key)
    if job["status"] not in {"review", "exported"} or "slots" not in job:
        abort(409)
    payload = body("selection", "confirmed")
    data = review_selection(job, payload)
    confirmed = review_selection(job, {"selection": payload.get("confirmed", {})})
    if any(data.get(sid) != photo for sid, photo in confirmed.items()):
        raise InvalidInput("Solo se pueden guardar fotos incluidas en el informe.")
    if not data:
        raise InvalidInput("Elige al menos una imagen.")
    picks = [(int(slot), photo) for slot, photo in sorted(data.items(), key=lambda x: int(x[0]))]
    job.pop("export_error", None)
    job.update(status="exporting", message="Generando Word y PDF…")
    QUEUE.submit(render_job, job, picks, [(int(sid), pid) for sid, pid in confirmed.items()])
    return jsonify(ok=True), 202


@app.get("/api/jobs/<key>/download/<kind>")
def download(key, kind):
    job = job_for(key)
    if kind not in {"docx", "pdf"} or job["status"] != "exported":
        abort(404)
    return send_file(
        job["path"] / f"resultado.{kind}",
        as_attachment=True,
        download_name=f"{Path(job['filename']).stem} - Resultado.{kind}",
    )


# ==================== ENTRENAMIENTO ====================


@app.get("/api/training/state")
def training_state():
    return jsonify(**training_page(TRAINING_JOB.copy()), schedule=training_clock.read_schedule())


@app.put("/api/training/schedule")
@serialized(TRAIN_LOCK)
def configure_training():
    data = body("time", "enabled")
    return jsonify(training_clock.configure(data.get("enabled"), data.get("time")))


@serialized(TRAIN_LOCK)
def check_training_schedule(now=None):
    if TRAINING_JOB["status"] == "running" or not training_clock.claim_due(now):
        return False
    if not snapshot()[0]["pending_samples"]:
        return False
    TRAINING_JOB.update(status="running", message="Preparando las fotos pendientes…")
    TRAIN_QUEUE.submit(_run_training, 336, 80, 6, "scheduled")
    return True


def training_loop(stop):
    while not stop.is_set():
        try:
            check_training_schedule()
        except Exception:
            app.logger.exception("Fallo al comprobar el horario de aprendizaje")
        stop.wait(10)


@app.get("/api/training/photos/<sample_id>")
def training_photo(sample_id):
    sample = snapshot()[1].get(sample_id)
    if not sample:
        abort(404)
    src_path = resolve_sample_image(sample)
    if not src_path.is_file():
        abort(404)
    edge = 1800 if request.args.get("full") == "1" else 420
    cache = WORK / f"train-{edge}-{sample_id}.jpg"
    if not cache.is_file():
        with Image.open(src_path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
            img.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".jpg", delete=False) as tmp:
                img.save(tmp, "JPEG", quality=84)
                staging = Path(tmp.name)
            staging.replace(cache)
    return send_file(cache, mimetype="image/jpeg")


@app.post("/api/training/samples")
@limited(1)
def add_training_samples():
    form_fields({"label", "zone", "topic", "detail", "description"}, {"photo", "photos"})
    label = string(request.form.get("label", ""))
    zone = string(request.form.get("zone", ""))
    topic = string(request.form.get("topic", ""))
    detail = string(request.form.get("detail", ""))
    description = string(request.form.get("description", ""), 2000)
    if not label:
        raise InvalidInput("Indica qué es la imagen (etiqueta o ficha del catálogo).")

    uploads = request.files.getlist("photos")
    if not uploads:
        single = request.files.get("photo")
        if single:
            uploads = [single]
    if not uploads:
        raise InvalidInput("Selecciona al menos una fotografía para añadir al entrenamiento.")

    items = []
    with tempfile.TemporaryDirectory(dir=WORK) as tmpdir:
        for upload in uploads:
            name = filename(upload)
            suffix = Path(name).suffix.lower()
            if suffix not in EXTENSIONS:
                raise InvalidInput("Elige únicamente fotos compatibles.")
            tmp_path = Path(tmpdir) / (uuid4().hex + suffix)
            upload.save(tmp_path)
            items.append(
                dict(
                    image_path=tmp_path,
                    label=label,
                    zone=zone,
                    topic=topic,
                    detail=detail,
                    description=description,
                    source="web",
                    original_name=name,
                )
            )
        try:
            added = [public_sample(sample) for sample in add_samples(items)]
        except ValueError as exc:
            raise InvalidInput(
                "No se guardó el lote. Comprueba que todas las imágenes se puedan abrir."
            ) from exc
    if not added:
        raise InvalidInput("No se encontraron imágenes válidas en la selección.")
    return jsonify(added=added, count=len(added)), 201


@app.patch("/api/training/samples/<sample_id>")
def edit_training_sample(sample_id):
    data = body("label", "zone", "topic", "detail", "description")
    if not data:
        abort(400)
    for name in data:
        data[name] = string(data[name], 2000 if name == "description" else 256)
    sample = update_sample(
        sample_id,
        label=data.get("label"),
        zone=data.get("zone"),
        topic=data.get("topic"),
        detail=data.get("detail"),
        description=data.get("description"),
    )
    return jsonify(sample=public_sample(sample))


@app.delete("/api/training/samples/<sample_id>")
def remove_training_sample(sample_id):
    delete_sample(sample_id)
    return jsonify(ok=True)


def review_item(job, slot, photo_id, source):
    from catalogo_capturas import class_label

    photo_path = job["photos"][photo_id]
    detail = slot.get("detail", "")
    label = class_label(slot["title"], detail)
    return dict(
        image_path=photo_path,
        label=label,
        zone=slot.get("zone", ""),
        topic=slot.get("topic", ""),
        detail=detail,
        description=slot.get("guidance", ""),
        source=source,
        original_name=job["names"].get(photo_id, photo_path.name),
        review_ref=f"{job['id']}:{slot['id']}",
    )


@app.post("/api/training/from-job/<key>")
@job_write
def import_from_job(key):
    job = job_for(key)
    slots_by_id = {s["id"]: s for s in job.get("slots", [])}
    payload = body("selection")
    if "slots" not in job:
        abort(409)
    pairs = (
        [(int(sid), pid) for sid, pid in review_selection(job, payload).items()]
        if "selection" in payload
        else job.get("last_picks") or []
    )
    if not pairs:
        raise InvalidInput("No hay selecciones confirmadas en este trabajo para importar.")
    added = add_samples([review_item(job, slots_by_id[sid], pid, "review") for sid, pid in pairs])
    return jsonify(ok=True, added=len(added))


def _run_training(resolution, epochs, threads, source="web"):
    try:
        TRAINING_JOB.update(status="running", message="Preparando Mistral, Decider XHigh y Decider Low…")
        meta = train_adapter_subprocess(
            resolution=resolution,
            threads=threads,
            epochs=epochs,
            source=source,
            progress_cb=lambda msg: TRAINING_JOB.update(message=msg),
        )
        result = dict(
            status="done",
            message=f"Tres modelos actualizados con {meta['num_samples']} fotos.",
            last_result=meta,
        )
    except Exception as err:
        stage = TRAINING_JOB.get("message", "")
        failed = next((name for name in ("Decider XHigh", "Decider Low", "Mistral") if name in stage), None)
        reason = f"No se pudo completar el entrenamiento de {failed}." if failed else "No se pudo entrenar."
        result = dict(
            status="error",
            message=failure_message(
                err, reason + " Se conserva la versión anterior. Comprueba los modelos locales y llama-server."
            ),
        )
    with TRAIN_LOCK:
        TRAINING_JOB.update(result)
        if TRAINING_JOB.get("pending_retrain"):
            TRAINING_JOB["pending_retrain"] = False
            params = TRAINING_JOB.get("auto_params") or (resolution, epochs, threads, "auto_decision")
            TRAINING_JOB.update(status="running", message="Incorporando nuevas decisiones al modelo…")
            TRAIN_QUEUE.submit(_run_training, *params)


@serialized(TRAIN_LOCK)
def schedule_auto_training(resolution=336, epochs=60, threads=6):
    """Programa un re-entrenamiento en segundo plano sin saturar la cola si llegan varias decisiones seguidas."""
    params = (resolution, epochs, threads, "auto_decision")
    TRAINING_JOB["auto_params"] = params
    if TRAINING_JOB["status"] == "running":
        TRAINING_JOB["pending_retrain"] = True
        return "queued"
    TRAINING_JOB.update(status="running", message="Aprendiendo de tu decisión…")
    TRAIN_QUEUE.submit(_run_training, *params)
    return "started"


@app.post("/api/jobs/<key>/feedback")
@job_write
def record_decision_feedback(key):
    """Guarda una confirmación humana y entrena solo si el usuario lo ha activado."""
    job = job_for(key)
    data = body(
        "slot_id", "photo_id", "is_manual", "save_training", "auto_train", "resolution", "threads", "epochs"
    )
    slot_id = number(data.get("slot_id"), 1, 500)
    photo_id = string(data.get("photo_id"))
    is_manual = flag(data.get("is_manual", False))
    save_training = flag(data.get("save_training", False))
    auto_train = flag(data.get("auto_train", False))
    resolution, epochs, threads = training_options({**job["settings"], **data})

    slot = next((s for s in job.get("slots", []) if s["id"] == slot_id), None)
    photo_path = job["photos"].get(photo_id)
    if not slot or not photo_path:
        raise InvalidInput("Recuadro o fotografía no válidos.")

    sample = None
    if save_training:
        sample = add_sample(**review_item(job, slot, photo_id, "manual_pc" if is_manual else "decision"))

    train_state = "saved_only" if save_training else "off"
    if save_training and auto_train:
        train_state = schedule_auto_training(resolution=resolution, epochs=epochs, threads=threads)

    return jsonify(
        ok=True,
        sample_id=sample["id"] if sample else None,
        pending_samples=snapshot()[0]["pending_samples"],
        training=train_state,
        job=TRAINING_JOB,
    )


@app.post("/api/training/process")
@serialized(TRAIN_LOCK)
def process_training():
    if TRAINING_JOB["status"] == "running":
        return jsonify(error="Ya hay un entrenamiento en curso."), 409
    resolution, epochs, threads = training_options(body("resolution", "epochs", "threads"))
    if not snapshot()[0]["unique_labels"]:
        raise InvalidInput("Añade al menos una foto con una etiqueta válida.")
    TRAINING_JOB.update(status="running", message="En cola de entrenamiento…")
    TRAIN_QUEUE.submit(_run_training, resolution, epochs, threads)
    return jsonify(ok=True), 202


@app.post("/api/training/test")
@limited(1)
def test_training_photo():
    form_fields(set(), {"photo"})
    upload = request.files.get("photo")
    if not upload or not upload.filename:
        raise InvalidInput("Sube una foto para probar el clasificador.")
    name = filename(upload)
    suffix = Path(name).suffix.lower()
    if suffix not in EXTENSIONS:
        raise InvalidInput("Formato de imagen no compatible.")
    with tempfile.TemporaryDirectory(dir=WORK) as tmpdir:
        tmp_path = Path(tmpdir) / (uuid4().hex + suffix)
        upload.save(tmp_path)
        try:
            read_photo(tmp_path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise InvalidInput("No se pudo abrir la foto. Prueba con otra imagen.") from exc
        result = test_classify_image_subprocess(tmp_path, top_k=4)
        result["image"] = name
    return jsonify(result)


# ==================== SERVIDOR MCP ====================


def _compute_suggestions(job, selection):
    columns = [i for i, slot in enumerate(job["slots"]) if str(slot["id"]) not in selection]
    if not columns:
        return {}
    keys = list(job["scored_keys"])
    identities = job["identities"]
    reserved = {identities.get(key, key) for key in selection.values()}
    rows_by_identity = {}
    for row, key in enumerate(keys):
        identity = identities[key]
        if identity not in reserved:
            rows_by_identity.setdefault(identity, []).append(row)
    if not rows_by_identity:
        return {}
    rejected = job.get("rejected")
    raw_scores = job["matrix"][:, columns].copy()
    if rejected is not None:
        raw_scores[rejected[:, columns]] = -1e6
    raw_scores[raw_scores <= 0.0] = -1e6
    valid_cols = [c_idx for c_idx in range(len(columns)) if np.any(raw_scores[:, c_idx] > 0.0)]
    if not valid_cols:
        return {}
    columns = [columns[c_idx] for c_idx in valid_cols]
    scores = raw_scores[:, valid_cols]
    best_rows = np.stack(
        [np.asarray(rows)[np.argmax(scores[rows], axis=0)] for rows in rows_by_identity.values()]
    )
    grouped = scores[best_rows, np.arange(len(columns))]
    n_real = grouped.shape[0]
    n_cols = grouped.shape[1]
    dummy = np.full((n_cols, n_cols), -1e6, dtype=np.float64)
    np.fill_diagonal(dummy, 0.0)
    padded = np.vstack([grouped, dummy])
    rows, cols = linear_sum_assignment(padded, maximize=True)
    suggestions = {}
    for row, col in zip(rows, cols, strict=True):
        if row >= n_real or grouped[row, col] <= 0.0:
            continue
        slot = job["slots"][columns[col]]
        photo = keys[best_rows[row, col]]
        suggestions[slot["id"]] = {
            **file_info(job, photo),
            "identity": identities[photo],
            "score": round(float(grouped[row, col]), 6),
        }
    return suggestions


def _mcp_job_lookup(key):
    with REGISTRY:
        job = JOBS.get(key)
        if not job:
            raise InvalidInput("Trabajo no encontrado.")
        job["touched"] = monotonic()
        return job


def _mcp_list_jobs():
    with REGISTRY:
        expire_jobs()
        rows = []
        for job in JOBS.values():
            eng = job.get("engine") if job.get("engine") in DECIDER_ENGINES else "decider"
            rows.append(
                {
                    "id": job["id"],
                    "status": job["status"],
                    "engine": eng,
                    "engine_label": DECIDER_ENGINES[eng][1],
                    "filename": job.get("filename", ""),
                    "photo_count": len(job.get("photos") or {}),
                    "slot_count": len(job.get("slots") or []),
                    "message": job.get("message", ""),
                }
            )
        return rows


def _mcp_create_classify_job(
    *, photos_dir, document_path=None, engine="decider", profile="equilibrado",
    use_trained=True, dedupe=True, pdf_protect=True,
):
    with REGISTRY:
        expire_jobs()
        if (
            len(JOBS) >= 40
            or sum(j["status"] in {"queued", "running", "exporting"} for j in JOBS.values()) >= 6
        ):
            raise InvalidInput("Hay demasiados trabajos en curso. Espera un momento.")
    settings = options({
        "decider_profile": profile,
        "use_trained": use_trained,
        "dedupe": dedupe,
        "pdf_protect": pdf_protect,
    })
    key = uuid4().hex
    path = WORK / key
    (path / "imagenes").mkdir(parents=True)
    job = dict(
        id=key,
        owner="mcp",
        touched=monotonic(),
        lock=RLock(),
        engine=engine,
        path=path,
        photos={},
        names={},
        paths={},
        identities={},
        skipped=[],
        use_embedded=False,
        settings=settings,
        status="queued",
        message="Preparando archivos…",
    )
    try:
        if document_path:
            src_doc = Path(document_path)
            (path / "origen").mkdir()
            dest_doc = path / "origen" / src_doc.name
            shutil.copyfile(src_doc, dest_doc)
            document_check(dest_doc)
            job["source"] = dest_doc
        else:
            raise InvalidInput("Selecciona una plantilla para clasificar las fotos.")
        job["filename"] = job["source"].name
        local_base = Path(photos_dir)
        total = 0
        for photo in sorted(local_base.rglob("*")):
            if photo.is_file() and photo.suffix.lower() in EXTENSIONS:
                if not photo.resolve().is_relative_to(local_base.resolve()) or photo.stat().st_size > MAX_IMAGE:
                    job["skipped"].append(photo.name)
                    continue
                total += photo.stat().st_size
                if total > app.config["MAX_CONTENT_LENGTH"] or len(job["photos"]) >= MAX_PHOTOS:
                    raise InvalidInput("El lote supera el límite permitido.")
                photo_key = uuid4().hex
                dest = path / "imagenes" / (photo_key + photo.suffix.lower())
                shutil.copyfile(photo, dest)
                job["photos"][photo_key] = dest
                job["names"][photo_key] = photo.name
                job["paths"][photo_key] = photo.relative_to(local_base).as_posix()
        if not job["photos"]:
            raise InvalidInput("No se encontraron fotos compatibles en la carpeta indicada.")
        with REGISTRY:
            JOBS[key] = job
            QUEUE.submit(run_job, job, "auto", "classify", settings)
    except Exception:
        with REGISTRY:
            JOBS.pop(key, None)
        shutil.rmtree(path, ignore_errors=True)
        raise
    return {"id": key, "status": job["status"], "engine": engine, "photo_count": len(job["photos"])}


def _mcp_create_convert_job(*, document_path, mode="auto", pdf_protect=True):
    with REGISTRY:
        expire_jobs()
        if (
            len(JOBS) >= 40
            or sum(j["status"] in {"queued", "running", "exporting"} for j in JOBS.values()) >= 6
        ):
            raise InvalidInput("Hay demasiados trabajos en curso. Espera un momento.")
    settings = options({"pdf_protect": pdf_protect})
    key = uuid4().hex
    path = WORK / key
    (path / "imagenes").mkdir(parents=True)
    (path / "origen").mkdir()
    src_doc = Path(document_path)
    dest_doc = path / "origen" / src_doc.name
    job = dict(
        id=key,
        owner="mcp",
        touched=monotonic(),
        lock=RLock(),
        engine="decider",
        path=path,
        photos={},
        names={},
        paths={},
        identities={},
        skipped=[],
        use_embedded=False,
        settings=settings,
        status="queued",
        message="Preparando conversión…",
    )
    try:
        shutil.copyfile(src_doc, dest_doc)
        document_check(dest_doc)
        job["source"] = dest_doc
        job["filename"] = dest_doc.name
        with REGISTRY:
            JOBS[key] = job
            QUEUE.submit(run_job, job, mode, "convert", settings)
    except Exception:
        with REGISTRY:
            JOBS.pop(key, None)
        shutil.rmtree(path, ignore_errors=True)
        raise
    return {"id": key, "status": job["status"], "filename": job["filename"]}


def _mcp_get_job(key, include_slots=True, include_candidates=False, candidate_limit=5):
    job = _mcp_job_lookup(key).copy()
    eng = job.get("engine") if job.get("engine") in DECIDER_ENGINES else "decider"
    _, eng_label, max_ram = DECIDER_ENGINES[eng]
    out = {
        "id": job["id"],
        "status": job["status"],
        "engine": eng,
        "engine_label": eng_label,
        "message": job.get("message", ""),
        "filename": job.get("filename", ""),
        "photo_count": len(job.get("photos") or {}),
        "skipped": job.get("skipped", []),
        "telemetry": system_telemetry(model_max_gb=max_ram),
    }
    if job.get("export_error"):
        out["export_error"] = job["export_error"]
    if job.get("learning"):
        out["learning"] = job["learning"]
    if job.get("slots") is not None:
        out["slot_count"] = len(job["slots"])
        if include_slots:
            slots_out = []
            for slot in job["slots"]:
                item = {
                    "id": slot["id"],
                    "title": slot["title"],
                    "zone": slot.get("zone", ""),
                    "topic": slot.get("topic", ""),
                    "detail": slot.get("detail", ""),
                    "candidate_count": len(slot.get("candidates") or []),
                }
                if include_candidates:
                    item["candidates"] = [
                        {"id": c["id"], "name": c["name"], "score": c["score"], "rank": c["rank"]}
                        for c in (slot.get("candidates") or [])[:candidate_limit]
                    ]
                slots_out.append(item)
            out["slots"] = slots_out
    if job["status"] == "exported":
        out["download_docx"] = f"/api/jobs/{job['id']}/download/docx"
        out["download_pdf"] = f"/api/jobs/{job['id']}/download/pdf"
    return out


def _mcp_suggest_job(key, selection):
    job = _mcp_job_lookup(key)
    with job["lock"]:
        if job["status"] not in {"review", "exported"} or "slots" not in job:
            raise InvalidInput("El trabajo aún no está listo para sugerencias.")
        valid_sel = review_selection(job, {"selection": selection})
        return _compute_suggestions(job, valid_sel)


def _mcp_export_job(key, selection, confirmed):
    job = _mcp_job_lookup(key)
    with job["lock"]:
        if job["status"] not in {"review", "exported"} or "slots" not in job:
            raise InvalidInput("El trabajo aún no está listo para exportar.")
        data = review_selection(job, {"selection": selection})
        conf = review_selection(job, {"selection": confirmed})
        if any(data.get(sid) != photo for sid, photo in conf.items()):
            raise InvalidInput("Las confirmadas deben formar parte de la selección.")
        if not data:
            raise InvalidInput("Selecciona al menos una foto para exportar.")
        picks = [(int(slot), photo) for slot, photo in sorted(data.items(), key=lambda x: int(x[0]))]
        job.pop("export_error", None)
        job.update(status="exporting", message="Generando Word y PDF…")
        QUEUE.submit(render_job, job, picks, [(int(sid), pid) for sid, pid in conf.items()])
        return {"id": key, "status": "exporting", "selected": len(picks)}


def _mcp_import_job_training(key):
    job = _mcp_job_lookup(key)
    with job["lock"]:
        if "slots" not in job:
            raise InvalidInput("El trabajo no tiene fichas procesadas.")
        slots_by_id = {s["id"]: s for s in job["slots"]}
        pairs = job.get("last_picks") or []
        if not pairs:
            raise InvalidInput("Exporta primero el trabajo para confirmar selecciones.")
        added = add_samples([review_item(job, slots_by_id[sid], pid, "review") for sid, pid in pairs])
        return {"imported": len(added)}


def _mcp_record_feedback(key, slot_id, photo_id, save_training=False):
    job = _mcp_job_lookup(key)
    with job["lock"]:
        slot = next((s for s in job.get("slots", []) if s["id"] == slot_id), None)
        if not slot or photo_id not in job["photos"]:
            raise InvalidInput("Recuadro o foto no válidos.")
        sample = None
        if save_training:
            sample = add_sample(**review_item(job, slot, photo_id, "mcp"))
        return {"sample_id": sample["id"] if sample else None}


def _mcp_delete_job(key):
    job = _mcp_job_lookup(key)
    with job["lock"]:
        if job["status"] not in {"review", "exported", "error"}:
            raise InvalidInput("No se puede eliminar un trabajo en ejecución.")
        with REGISTRY:
            JOBS.pop(key, None)
        shutil.rmtree(job["path"], ignore_errors=True)


def _mcp_start_training(resolution, epochs, threads):
    with TRAIN_LOCK:
        if TRAINING_JOB["status"] == "running":
            raise InvalidInput("Ya hay un entrenamiento en curso.")
        if not snapshot()[0]["unique_labels"]:
            raise InvalidInput("Añade al menos una foto con etiqueta válida antes de entrenar.")
        TRAINING_JOB.update(status="running", message="Entrenamiento iniciado vía MCP…")
        TRAIN_QUEUE.submit(_run_training, resolution, epochs, threads, "mcp")
        return TRAINING_JOB.copy()


MCP_HOOKS = {
    "list_jobs": _mcp_list_jobs,
    "create_classify_job": _mcp_create_classify_job,
    "create_convert_job": _mcp_create_convert_job,
    "get_job": _mcp_get_job,
    "suggest_job": _mcp_suggest_job,
    "export_job": _mcp_export_job,
    "import_job_training": _mcp_import_job_training,
    "record_feedback": _mcp_record_feedback,
    "delete_job": _mcp_delete_job,
    "start_training": _mcp_start_training,
    "training_job": lambda: TRAINING_JOB.copy(),
    "mcp_enabled": lambda: MCP_STATE["enabled"],
}


@app.get("/api/mcp/status")
def mcp_status():
    http_url = request.host_url + "mcp"
    mcp_script = str((Path(__file__).resolve().parent / "mcp_server.py").resolve())
    stdio_script = f'"{sys.executable}" -u "{mcp_script}"'
    return jsonify(
        enabled=MCP_STATE["enabled"],
        version=MCP_SERVER_INFO["version"],
        http_url=http_url,
        stdio_command=stdio_script,
        tools=[{"name": t["name"], "description": t["description"]} for t in MCP_TOOLS],
        prompts=[{"name": p["name"], "description": p["description"]} for p in MCP_PROMPTS],
        logs=list(reversed(get_mcp_logs()[-25:])),
        configs={
            "http": {
                "mcpServers": {
                    "docuforma": {
                        "url": http_url,
                    }
                }
            },
            "stdio": {
                "mcpServers": {
                    "docuforma": {
                        "command": sys.executable,
                        "args": ["-u", mcp_script],
                    }
                }
            },
        },
    )


@app.post("/api/mcp/toggle")
@serialized(REGISTRY)
def mcp_toggle():
    data = body("enabled")
    if "enabled" in data:
        MCP_STATE["enabled"] = flag(data["enabled"])
    else:
        MCP_STATE["enabled"] = not MCP_STATE["enabled"]
    return jsonify(enabled=MCP_STATE["enabled"])


@app.route("/mcp", methods=["GET", "POST", "OPTIONS"])
@limited(3)
def mcp_endpoint():
    if request.method == "OPTIONS":
        return Response("", status=204)
    if not MCP_STATE["enabled"]:
        return jsonify(
            jsonrpc="2.0",
            id=None,
            error={
                "code": -32000,
                "message": "Servidor MCP pausado desde la web de DocuForma. Actívalo en Ajustes → MCP.",
            },
        ), 503
    if request.method == "GET":
        return jsonify(
            status="ready",
            server=MCP_SERVER_INFO["name"],
            version=MCP_SERVER_INFO["version"],
            transport="streamable-http",
            tools=[t["name"] for t in MCP_TOOLS],
            prompts=[p["name"] for p in MCP_PROMPTS],
        )
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(jsonrpc="2.0", id=None, error={"code": -32700, "message": "Invalid JSON"}), 400
    if isinstance(payload, list):
        if not 1 <= len(payload) <= 16:
            abort(400)
        responses = [
            r for r in (handle_mcp_rpc(item, http=True, hooks=MCP_HOOKS) for item in payload) if r is not None
        ]
        return jsonify(responses) if responses else Response("", status=202)
    resp = handle_mcp_rpc(payload, http=True, hooks=MCP_HOOKS)
    if resp is None:
        return Response("", status=202)
    return jsonify(resp)


if __name__ == "__main__":
    if os.name == "posix":
        os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from waitress import serve

    port = number(os.environ.get("DOCUFORMA_PORT", "6767"), 1024, 65535)
    app.config["SESSION_COOKIE_NAME"] = f"docuforma_{port}"
    print(f"DocuForma disponible en http://127.0.0.1:{port}/", flush=True)
    stop = Event()
    cleaner = Thread(target=cleanup_loop, args=(stop,), daemon=True)
    scheduler = Thread(target=training_loop, args=(stop,), daemon=True)
    cleaner.start()
    scheduler.start()
    try:
        serve(app, host="127.0.0.1", port=port, threads=6, max_request_body_size=1024**3, channel_timeout=600)
    finally:
        stop.set()
        cleaner.join()
        scheduler.join()