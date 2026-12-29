#!/usr/bin/env python3
"""Servidor MCP (JSON-RPC 2.0 sobre stdio y Streamable HTTP) para control completo de DocuForma."""

import base64
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "motor"
DEFAULT_PHOTOS_DIR = ROOT / "datos" / "fotos_proyecto"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from guard import InvalidInput, MAX_IMAGE, flag, fields, number, string  # noqa: E402
from processes import system_telemetry, test_classify_image_subprocess, train_adapter_subprocess  # noqa: E402
import training_clock  # noqa: E402

from clasificar_fotos import EXTENSIONS, read_photo  # noqa: E402
from conversion import DOCUMENT_EXTENSIONS  # noqa: E402
from file_lock import exclusive_file_lock  # noqa: E402
from entrenar_mistral import (  # noqa: E402
    TRAIN_DIR,
    add_sample,
    add_samples,
    dataset_summary,
    delete_sample,
    ensure_dirs,
    get_catalog,
    load_dataset,
    resolve_sample_image,
    update_sample,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

SERVER_INFO = {
    "name": "docuforma-mcp",
    "version": "2.0.0",
}
PROTOCOL_VERSION = "2024-11-05"
MCP_LOG_FILE = TRAIN_DIR / "mcp_log.json"

ENGINE_META = {
    "decider": {"label": "Mistral + Decider XHigh", "max_ram_gb": 5.1},
    "decider_low": {"label": "Mistral + Decider Low", "max_ram_gb": 3.9},
}

TOOLS = [
    # --- Catálogo y fotos ---
    {
        "name": "listar_catalogo",
        "description": (
            "Devuelve todas las fichas/recuadros del entrenamiento (zona, tema, título, "
            "subtítulo y pauta) para saber qué etiquetas exactas existen al entrenar o clasificar."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "filtro": {
                    "type": "string",
                    "description": "Texto opcional para filtrar por zona, tema o título.",
                }
            },
        },
    },
    {
        "name": "listar_fotos_disponibles",
        "description": (
            "Lista las fotografías disponibles en datos/fotos_proyecto (o en una carpeta autorizada), "
            "indicando su ruta absoluta y si ya están etiquetadas en el dataset de entrenamiento."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "carpeta": {
                    "type": "string",
                    "description": "Ruta absoluta opcional de carpeta de imágenes. Por defecto usa datos/fotos_proyecto.",
                },
                "solo_sin_etiquetar": {
                    "type": "boolean",
                    "description": "Si es true, devuelve únicamente fotos que aún no están en el dataset.",
                },
                "limite": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Máximo de resultados a devolver (por defecto 100).",
                },
            },
        },
    },
    {
        "name": "obtener_foto_preview",
        "description": (
            "Devuelve una vista previa reducida (image/jpeg base64) y metadatos de una fotografía "
            "en disco para inspeccionarla visualmente."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruta_foto": {"type": "string", "description": "Ruta absoluta de la imagen en disco."},
                "max_lado": {
                    "type": "integer",
                    "minimum": 128,
                    "maximum": 1600,
                    "description": "Tamaño máximo en píxeles (por defecto 768).",
                },
            },
            "required": ["ruta_foto"],
        },
    },
    {
        "name": "obtener_muestra_preview",
        "description": "Devuelve una vista previa JPEG (base64) y metadatos de una muestra del dataset por su id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "description": "ID de la muestra en el dataset."},
                "max_lado": {
                    "type": "integer",
                    "minimum": 128,
                    "maximum": 1600,
                    "description": "Tamaño máximo en píxeles (por defecto 768).",
                },
            },
            "required": ["sample_id"],
        },
    },
    # --- Dataset y entrenamiento ---
    {
        "name": "agregar_muestra_entrenamiento",
        "description": (
            "Añade una fotografía etiquetada al conjunto de entrenamiento de los tres modelos locales. "
            "Usa preferiblemente títulos del catálogo (listar_catalogo) y una descripción visual rica."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruta_foto": {"type": "string", "description": "Ruta absoluta de la foto."},
                "etiqueta": {"type": "string", "description": "Título de la ficha o nombre exacto del equipo."},
                "zona": {"type": "string", "description": "Zona opcional."},
                "tema": {"type": "string", "description": "Tema o familia opcional."},
                "detalle": {"type": "string", "description": "Subtítulo o detalle opcional."},
                "descripcion": {"type": "string", "description": "Descripción visual detallada."},
            },
            "required": ["ruta_foto", "etiqueta"],
        },
    },
    {
        "name": "agregar_lote_entrenamiento",
        "description": "Añade múltiples fotografías etiquetadas al dataset en una sola llamada (1–100).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "muestras": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ruta_foto": {"type": "string"},
                            "etiqueta": {"type": "string"},
                            "zona": {"type": "string"},
                            "tema": {"type": "string"},
                            "detalle": {"type": "string"},
                            "descripcion": {"type": "string"},
                        },
                        "required": ["ruta_foto", "etiqueta"],
                    },
                }
            },
            "required": ["muestras"],
        },
    },
    {
        "name": "editar_muestra_entrenamiento",
        "description": "Edita etiqueta, zona, tema, detalle o descripción de una muestra existente por su ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sample_id": {"type": "string", "description": "ID de la muestra a modificar."},
                "etiqueta": {"type": "string", "description": "Nueva etiqueta (opcional)."},
                "zona": {"type": "string", "description": "Nueva zona (opcional)."},
                "tema": {"type": "string", "description": "Nuevo tema o familia (opcional)."},
                "detalle": {"type": "string", "description": "Nuevo subtítulo o detalle (opcional)."},
                "descripcion": {"type": "string", "description": "Nueva descripción visual (opcional)."},
            },
            "required": ["sample_id"],
        },
    },
    {
        "name": "listar_dataset_entrenamiento",
        "description": (
            "Muestra las muestras del dataset, resumen y cuántas faltan por procesar. "
            "Admite paginación, filtro y búsqueda de texto."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limite": {"type": "integer", "minimum": 1, "maximum": 500},
                "desplazamiento": {"type": "integer", "minimum": 0, "maximum": 10000000},
                "incluir_muestras": {"type": "boolean"},
                "filtro": {
                    "type": "string",
                    "description": "Filtro opcional: all, pending, review, trained, mcp o manual.",
                },
                "buscar": {"type": "string", "description": "Texto opcional para buscar en etiqueta/tema/archivo."},
            },
        },
    },
    {
        "name": "eliminar_muestra_entrenamiento",
        "description": "Elimina una muestra del dataset de entrenamiento por su id.",
        "inputSchema": {
            "type": "object",
            "properties": {"sample_id": {"type": "string", "description": "ID de la muestra a eliminar."}},
            "required": ["sample_id"],
        },
    },
    {
        "name": "procesar_entrenamiento",
        "description": (
            "Entrena Mistral, Decider XHigh y Decider Low con las fotos válidas. "
            "Con segundo_plano=true (vía web HTTP) lanza el entrenamiento en cola sin bloquear."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "resolucion": {
                    "type": "integer",
                    "minimum": 224,
                    "maximum": 448,
                    "description": "Resolución visual: 224, 336 o 448 (por defecto 336).",
                },
                "epochs": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 300,
                    "description": "Épocas del adaptador de Mistral (por defecto 80).",
                },
                "hilos": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 12,
                    "description": "Hilos de CPU (por defecto 6).",
                },
                "segundo_plano": {
                    "type": "boolean",
                    "description": "Si es true y el servidor web está activo, inicia el entrenamiento en segundo plano.",
                },
            },
        },
    },
    {
        "name": "gestionar_horario_entrenamiento",
        "description": (
            "Consulta o actualiza el horario diario de autoentrenamiento (enabled y time HH:MM). "
            "Si no pasas parámetros, solo devuelve el estado actual."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "Activar o desactivar el horario diario."},
                "time": {"type": "string", "description": "Hora diaria en formato HH:MM (24h)."},
            },
        },
    },
    {
        "name": "estado_modelo",
        "description": "Devuelve el estado y métricas del modelo entrenado activo, historial y dataset.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "probar_clasificacion",
        "description": (
            "Clasifica una foto con Mistral y los adaptadores de decisión disponibles, "
            "mostrando las top predicciones con y sin entrenamiento."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruta_foto": {"type": "string", "description": "Ruta absoluta de la foto a probar."},
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Número de predicciones (por defecto 5).",
                },
            },
            "required": ["ruta_foto"],
        },
    },
    # --- Trabajos de clasificación y exportación (vía servidor web) ---
    {
        "name": "listar_trabajos",
        "description": "Lista los trabajos de clasificación/conversión activos y recientes en el servidor web.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "crear_trabajo_clasificacion",
        "description": (
            "Crea y encola un trabajo de clasificación en el servidor web usando solo los motores locales "
            "('decider' = Mistral + Decider XHigh o 'decider_low' = Mistral + Decider Low) con el filtro "
            "de fotos por defecto (estricto, permitir fichas vacías)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["ruta_documento"],
            "properties": {
                "carpeta_fotos": {
                    "type": "string",
                    "description": "Carpeta autorizada de fotos (por defecto datos/fotos_proyecto).",
                },
                "ruta_documento": {
                    "type": "string",
                    "description": "Plantilla obligatoria (.docx, .pdf, .odt, etc.).",
                },
                "motor": {
                    "type": "string",
                    "description": "Motor local: 'decider' (XHigh, 5,1 GB RAM) o 'decider_low' (Low, 3,9 GB RAM).",
                },
                "perfil": {
                    "type": "string",
                    "description": "Perfil de revisión: 'rapido', 'equilibrado' o 'exhaustivo'.",
                },
                "usar_entrenamiento": {"type": "boolean"},
                "evitar_duplicadas": {"type": "boolean"},
                "proteger_pdf": {"type": "boolean"},
            },
        },
    },
    {
        "name": "crear_trabajo_conversion",
        "description": "Convierte un documento autorizado (.pdf, .docx, .odt, .pptx, etc.) a Word/PDF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruta_documento": {"type": "string", "description": "Ruta absoluta del documento autorizado."},
                "modo": {"type": "string", "description": "Diseño origen: 'auto', 'antiguo' o 'actual'."},
                "proteger_pdf": {"type": "boolean"},
            },
            "required": ["ruta_documento"],
        },
    },
    {
        "name": "estado_trabajo",
        "description": (
            "Consulta el estado, mensaje, telemetría en tiempo real (RAM/CPU/progreso) y resultados de un trabajo."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "ID hexadecimal del trabajo."},
                "incluir_fichas": {"type": "boolean", "description": "Incluir resumen de fichas cuando esté listo."},
                "incluir_candidatos": {"type": "boolean", "description": "Incluir candidatos por ficha."},
                "limite_candidatos": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Máximo de candidatos por ficha (por defecto 5).",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "sugerir_asignacion_trabajo",
        "description": "Calcula la asignación óptima (húngara) de fotos restantes para un trabajo en revisión.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "ID del trabajo."},
                "seleccion_actual": {
                    "type": "object",
                    "description": "Mapa opcional {slot_id: photo_id} con selecciones fijas ya elegidas.",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "exportar_trabajo",
        "description": "Genera Word y PDF de un trabajo en revisión con la selección indicada.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "ID del trabajo."},
                "seleccion": {
                    "type": "object",
                    "description": "Mapa obligatorio {slot_id: photo_id} con las fotos asignadas.",
                },
                "confirmadas": {
                    "type": "object",
                    "description": "Mapa opcional {slot_id: photo_id} (subconjunto de seleccion) para guardar en entrenamiento.",
                },
            },
            "required": ["job_id", "seleccion"],
        },
    },
    {
        "name": "importar_trabajo_a_entrenamiento",
        "description": "Importa las fotos confirmadas de un trabajo exportado al dataset de entrenamiento.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string", "description": "ID del trabajo."}},
            "required": ["job_id"],
        },
    },
    {
        "name": "registrar_feedback_decision",
        "description": "Registra feedback de una corrección manual (ficha ↔ foto) para mejorar el modelo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "ID del trabajo."},
                "slot_id": {"type": "integer", "minimum": 1, "maximum": 500},
                "photo_id": {"type": "string", "description": "ID de la foto."},
                "guardar_entrenamiento": {"type": "boolean"},
            },
            "required": ["job_id", "slot_id", "photo_id"],
        },
    },
    {
        "name": "eliminar_trabajo",
        "description": "Descarta un trabajo terminado o con error y limpia sus archivos temporales.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string", "description": "ID del trabajo."}},
            "required": ["job_id"],
        },
    },
    # --- Telemetría, logs y resumen ---
    {
        "name": "estado_sistema",
        "description": (
            "Devuelve telemetría en tiempo real de RAM, CPU, proceso activo, motores habilitados, "
            "estado del entrenamiento en segundo plano, LibreOffice y MCP."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "listar_logs_mcp",
        "description": "Devuelve la actividad reciente registrada por el servidor MCP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limite": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 60,
                    "description": "Máximo de entradas (por defecto 20).",
                }
            },
        },
    },
    {
        "name": "obtener_resumen_completo",
        "description": (
            "Instantánea integral: estado del sistema (RAM/CPU/carga), modelo activo, resumen del dataset, "
            "horario diario, trabajos recientes y estado MCP."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
]

PROMPTS = [
    {
        "name": "entrenar_carpeta_fotos",
        "description": "Guía paso a paso para revisar fotos, etiquetarlas y procesar el entrenamiento.",
        "arguments": [
            {
                "name": "carpeta",
                "description": "Carpeta de fotos a revisar (opcional, por defecto datos/fotos_proyecto).",
                "required": False,
            }
        ],
    },
    {
        "name": "flujo_completo_informe",
        "description": "Flujo completo: telemetría, clasificación, asignación óptima, exportación y aprendizaje.",
        "arguments": [
            {
                "name": "carpeta",
                "description": "Carpeta de fotos a clasificar (opcional, por defecto datos/fotos_proyecto).",
                "required": False,
            },
            {
                "name": "motor",
                "description": "Motor: 'decider' (XHigh) o 'decider_low' (Low).",
                "required": False,
            },
        ],
    },
    {
        "name": "auditar_y_mejorar_dataset",
        "description": "Revisa muestras marcadas para revisión, corrige etiquetas, entrena y valida.",
        "arguments": [],
    },
]


def _append_log(tool_name, ok, summary):
    try:
        ensure_dirs()
        with exclusive_file_lock(TRAIN_DIR / ".mcp.lock"):
            _write_log(tool_name, ok, summary)
    except OSError:
        logging.warning("No se pudo guardar la actividad MCP.")


def _write_log(tool_name, ok, summary):
    ensure_dirs()
    entries = []
    if MCP_LOG_FILE.is_file():
        try:
            entries = json.loads(MCP_LOG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            entries = []
    entries.append(
        {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool": tool_name,
            "ok": ok,
            "summary": str(summary)[:240],
        }
    )
    entries = entries[-60:]
    with tempfile.NamedTemporaryFile("w", dir=TRAIN_DIR, suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(entries, tmp, ensure_ascii=False, indent=2)
        staging = Path(tmp.name)
    staging.replace(MCP_LOG_FILE)


def get_mcp_logs():
    if not MCP_LOG_FILE.is_file():
        return []
    try:
        return json.loads(MCP_LOG_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _text_result(data):
    return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]}


LIMITS = {
    "limite": (1, 500),
    "desplazamiento": (0, 10000000),
    "max_lado": (128, 1600),
    "epochs": (10, 300),
    "hilos": (1, 12),
    "resolucion": (224, 448),
    "top_k": (1, 20),
    "slot_id": (1, 500),
    "limite_candidatos": (1, 20),
}


def checked_path(value, http, *, directory=False, document=False):
    path = Path(value).expanduser().resolve()
    if http:
        roots = [
            ROOT / "datos",
            ROOT / "plantillas",
            *(Path(v).expanduser() for v in os.environ.get("DOCUFORMA_MCP_DIRS", "").split(os.pathsep) if v),
        ]
        if not any(path.is_relative_to(root.resolve()) for root in roots):
            raise InvalidInput("Usa una ruta autorizada dentro de datos/ o plantillas/.")
    if directory:
        if not path.is_dir():
            raise InvalidInput("No se encontró la carpeta de fotos.")
    elif document:
        if path.suffix.lower() not in DOCUMENT_EXTENSIONS or not path.is_file():
            raise InvalidInput("Selecciona un documento compatible.")
    elif path.suffix.lower() not in EXTENSIONS or not path.is_file() or path.stat().st_size > MAX_IMAGE:
        raise InvalidInput("Selecciona una imagen compatible de hasta 48 MB.")
    return path


def _validate_selection_map(value):
    if not isinstance(value, dict) or len(value) > 500:
        raise InvalidInput("Se esperaba un mapa {slot_id: photo_id} válido.")
    cleaned = {}
    for k, v in value.items():
        ks = string(str(k), 16)
        vs = string(v, 64) if isinstance(v, str) else ""
        if not ks.isdigit() or not vs:
            raise InvalidInput("Las claves de selección deben ser números de ficha con ID de foto.")
        cleaned[ks] = vs
    return cleaned


def validate_arguments(args, schema, http):
    fields(args, schema["properties"])
    if not set(schema.get("required", [])) <= args.keys():
        raise InvalidInput("Faltan datos obligatorios.")
    result = {}
    for key, value in args.items():
        spec = schema["properties"][key]
        if spec["type"] == "integer":
            if type(value) is not int:
                raise InvalidInput("Se esperaba un número entero.")
            lo, hi = LIMITS[key]
            if key == "limite" and spec.get("maximum") == 60:
                hi = 60
            result[key] = number(value, lo, hi)
        elif spec["type"] == "boolean":
            result[key] = flag(value)
        elif spec["type"] == "array":
            if not isinstance(value, list) or not 1 <= len(value) <= 100:
                raise InvalidInput("Selecciona entre 1 y 100 muestras.")
            result[key] = [validate_arguments(item, spec["items"], http) for item in value]
        elif spec["type"] == "object":
            result[key] = _validate_selection_map(value)
        else:
            max_len = 2048 if key in {"carpeta", "carpeta_fotos", "ruta_foto", "ruta_documento", "descripcion"} else 256
            text = string(value, max_len)
            if key in {"carpeta", "carpeta_fotos"} and text:
                text = str(checked_path(text, http, directory=True))
            elif key == "ruta_foto" and text:
                text = str(checked_path(text, http))
            elif key == "ruta_documento" and text:
                text = str(checked_path(text, http, document=True))
            if not text and key in schema.get("required", []):
                raise InvalidInput("Completa los campos obligatorios.")
            result[key] = text
    return result


def _preview_payload(path, max_side):
    with read_photo(path) as img:
        orig_size = img.size
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, "JPEG", quality=84)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return orig_size, b64


def _require_hook(hooks, name):
    if not hooks or name not in hooks:
        raise InvalidInput(
            "Esta acción requiere conectarse al servidor MCP HTTP de la web activa (/mcp)."
        )
    return hooks[name]


def _system_snapshot(hooks=None):
    tel = system_telemetry()
    info = {
        "server": SERVER_INFO,
        "telemetry": tel,
        "engines": ENGINE_META,
        "libreoffice_available": bool(shutil.which("soffice")),
        "photos_dir_exists": DEFAULT_PHOTOS_DIR.is_dir(),
        "schedule": training_clock.read_schedule(),
    }
    if hooks and "training_job" in hooks:
        info["training_job"] = hooks["training_job"]()
    if hooks and "mcp_enabled" in hooks:
        info["mcp_enabled"] = hooks["mcp_enabled"]()
    return info


def _filter_samples(rows, filtro, buscar):
    query = (buscar or "").strip().casefold()
    category = (filtro or "all").strip().casefold()
    predicates = {
        "all": lambda s: True,
        "pending": lambda s: not (s.get("trained_in_version") or s.get("catalog_review")),
        "review": lambda s: bool(s.get("catalog_review")),
        "trained": lambda s: bool(s.get("trained_in_version")),
        "mcp": lambda s: s.get("source") == "mcp",
        "manual": lambda s: s.get("source") != "mcp",
    }
    if category not in predicates:
        raise InvalidInput("Filtro desconocido. Usa: all, pending, review, trained, mcp o manual.")
    fields_to_search = ("label", "zone", "topic", "detail", "filename", "description")
    return [
        s
        for s in rows
        if predicates[category](s)
        and (not query or query in " ".join(str(s.get(k, "")) for k in fields_to_search).casefold())
    ]


def _call_tool(name, args, http=False, hooks=None):
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if not tool:
        raise InvalidInput("Herramienta desconocida.")
    args = validate_arguments(args, tool["inputSchema"], http)

    if name == "listar_catalogo":
        items = get_catalog()
        filtro = (args.get("filtro") or "").strip().casefold()
        if filtro:
            items = [
                it
                for it in items
                if filtro
                in f"{it['zone']} {it['topic']} {it['title']} {it['detail']} {it['guidance']}".casefold()
            ]
        _append_log(name, True, f"{len(items)} fichas devueltas")
        return _text_result({"total": len(items), "fichas": items})

    if name == "listar_fotos_disponibles":
        base = Path(args["carpeta"]) if args.get("carpeta") else DEFAULT_PHOTOS_DIR
        if not base.is_dir():
            raise InvalidInput(f"La carpeta no existe: {base}")
        ds = load_dataset()
        labeled_names = {s["filename"] for s in ds["samples"]}
        labeled_paths = {str(resolve_sample_image(s)) for s in ds["samples"]}
        only_unlabeled = bool(args.get("solo_sin_etiquetar", False))
        limit = max(1, min(int(args.get("limite", 100)), 500))
        found = []
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                continue
            if not p.resolve().is_relative_to(base.resolve()):
                continue
            is_labeled = (p.name in labeled_names) or (str(p.resolve()) in labeled_paths)
            if only_unlabeled and is_labeled:
                continue
            found.append(
                {
                    "ruta": str(p.resolve()),
                    "nombre": p.name,
                    "carpeta_relativa": str(p.parent.relative_to(base)),
                    "etiquetada": is_labeled,
                }
            )
            if len(found) >= limit:
                break
        _append_log(name, True, f"{len(found)} fotos listadas en {base.name}")
        return _text_result({"carpeta": str(base.resolve()), "total_devueltas": len(found), "fotos": found})

    if name == "obtener_foto_preview":
        path = Path(args["ruta_foto"])
        if not path.is_file():
            raise InvalidInput("Imagen no encontrada.")
        max_side = max(128, min(int(args.get("max_lado", 768)), 1600))
        orig_size, b64 = _preview_payload(path, max_side)
        _append_log(name, True, f"Preview enviada de {path.name}")
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {"ruta": str(path.resolve()), "nombre": path.name, "dimensiones_originales": orig_size},
                        ensure_ascii=False,
                    ),
                },
                {"type": "image", "data": b64, "mimeType": "image/jpeg"},
            ]
        }

    if name == "obtener_muestra_preview":
        ds = load_dataset()
        sample = next((s for s in ds["samples"] if s["id"] == args["sample_id"]), None)
        if not sample:
            raise InvalidInput("No se encontró la muestra.")
        path = resolve_sample_image(sample)
        if not path.is_file():
            raise InvalidInput("La imagen asociada a la muestra no existe en disco.")
        max_side = max(128, min(int(args.get("max_lado", 768)), 1600))
        orig_size, b64 = _preview_payload(path, max_side)
        _append_log(name, True, f"Preview de muestra {sample['id']}")
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "id": sample["id"],
                            "label": sample.get("label"),
                            "filename": sample.get("filename"),
                            "dimensiones_originales": orig_size,
                        },
                        ensure_ascii=False,
                    ),
                },
                {"type": "image", "data": b64, "mimeType": "image/jpeg"},
            ]
        }

    if name == "agregar_muestra_entrenamiento":
        sample = add_sample(
            args["ruta_foto"],
            args["etiqueta"],
            zone=args.get("zona", ""),
            topic=args.get("tema", ""),
            detail=args.get("detalle", ""),
            description=args.get("descripcion", ""),
            source="mcp",
        )
        _append_log(name, True, f"Añadida '{sample['label']}' ({sample['filename']})")
        return _text_result({"ok": True, "muestra": sample})

    if name == "agregar_lote_entrenamiento":
        items = args.get("muestras") or []
        added = add_samples(
            [
                dict(
                    image_path=it["ruta_foto"],
                    label=it["etiqueta"],
                    zone=it.get("zona", ""),
                    topic=it.get("tema", ""),
                    detail=it.get("detalle", ""),
                    description=it.get("descripcion", ""),
                    source="mcp",
                )
                for it in items
            ]
        )
        rows = [{key: sample[key] for key in ("id", "filename", "label")} for sample in added]
        _append_log(name, True, f"Lote de {len(rows)} muestras guardado")
        return _text_result({"ok": True, "agregadas": len(rows), "errores": [], "muestras": rows})

    if name == "editar_muestra_entrenamiento":
        updates = {}
        mapping = {
            "etiqueta": "label",
            "zona": "zone",
            "tema": "topic",
            "detalle": "detail",
            "descripcion": "description",
        }
        for src, dst in mapping.items():
            if src in args:
                updates[dst] = args[src]
        if not updates:
            raise InvalidInput("Indica al menos un campo para editar.")
        updated = update_sample(args["sample_id"], **updates)
        _append_log(name, True, f"Editada muestra {args['sample_id']}")
        return _text_result({"ok": True, "muestra": updated})

    if name == "listar_dataset_entrenamiento":
        data = load_dataset()
        summary = dataset_summary(data)
        payload = {"resumen": summary}
        if args.get("incluir_muestras", True):
            rows = _filter_samples(data["samples"], args.get("filtro", "all"), args.get("buscar", ""))
            start = args.get("desplazamiento", 0)
            limit = args.get("limite", 100 if "desplazamiento" in args else len(rows))
            payload["muestras"] = rows[start : start + limit]
            payload["total"] = len(rows)
            payload["desplazamiento"] = start
        _append_log(
            name, True, f"{summary['total_samples']} muestras ({summary['pending_samples']} pendientes)"
        )
        return _text_result(payload)

    if name == "eliminar_muestra_entrenamiento":
        delete_sample(args["sample_id"])
        _append_log(name, True, f"Eliminada muestra {args['sample_id']}")
        return _text_result({"ok": True, "eliminada": args["sample_id"]})

    if name == "procesar_entrenamiento":
        resolution = int(args.get("resolucion", 336))
        if resolution not in {224, 336, 448}:
            raise InvalidInput("La resolución debe ser 224, 336 o 448.")
        epochs = max(10, min(int(args.get("epochs", 80)), 300))
        threads = max(1, min(int(args.get("hilos", 6)), 12))
        if args.get("segundo_plano") and hooks and "start_training" in hooks:
            job_state = hooks["start_training"](resolution, epochs, threads)
            _append_log(name, True, f"Entrenamiento en cola ({resolution}px, {epochs} ep)")
            return _text_result({"ok": True, "en_segundo_plano": True, "estado": job_state})
        meta = train_adapter_subprocess(resolution=resolution, threads=threads, epochs=epochs, source="mcp")
        _append_log(
            name,
            True,
            f"Modelo v{meta['version']} entrenado ({meta['num_samples']} muestras, top1={meta['metrics'].get('trained_top1')})",
        )
        return _text_result({"ok": True, "modelo": meta})

    if name == "gestionar_horario_entrenamiento":
        if "enabled" in args or "time" in args:
            current = training_clock.read_schedule()
            enabled = args.get("enabled", bool(current.get("enabled")))
            time_str = args.get("time", current.get("time") or "22:00")
            try:
                saved = training_clock.configure(enabled, time_str)
            except ValueError as err:
                raise InvalidInput(str(err)) from err
            _append_log(name, True, f"Horario {'activo' if enabled else 'pausado'} ({time_str})")
            return _text_result({"ok": True, "horario": saved})
        return _text_result({"horario": training_clock.read_schedule()})

    if name == "estado_modelo":
        summary = dataset_summary()
        _append_log(name, True, f"Modelo v{summary['model'].get('version', 0)}")
        return _text_result(summary)

    if name == "probar_clasificacion":
        result = test_classify_image_subprocess(args["ruta_foto"], top_k=int(args.get("top_k", 5)))
        _append_log(name, True, f"Probada {Path(args['ruta_foto']).name}")
        return _text_result(result)

    if name == "listar_trabajos":
        rows = _require_hook(hooks, "list_jobs")()
        _append_log(name, True, f"{len(rows)} trabajos listados")
        return _text_result({"total": len(rows), "trabajos": rows})

    if name == "crear_trabajo_clasificacion":
        engine = args.get("motor", "decider")
        if engine not in ENGINE_META:
            raise InvalidInput("Motor inválido. Usa 'decider' (XHigh) o 'decider_low' (Low).")
        perfil = args.get("perfil", "equilibrado")
        if perfil not in {"rapido", "equilibrado", "exhaustivo"}:
            raise InvalidInput("Perfil inválido. Usa 'rapido', 'equilibrado' o 'exhaustivo'.")
        folder = args.get("carpeta_fotos") or str(DEFAULT_PHOTOS_DIR)
        created = _require_hook(hooks, "create_classify_job")(
            photos_dir=folder,
            document_path=args["ruta_documento"],
            engine=engine,
            profile=perfil,
            use_trained=args.get("usar_entrenamiento", True),
            dedupe=args.get("evitar_duplicadas", True),
            pdf_protect=args.get("proteger_pdf", True),
        )
        _append_log(name, True, f"Trabajo {created['id'][:8]} creado ({engine})")
        return _text_result({"ok": True, "trabajo": created})

    if name == "crear_trabajo_conversion":
        modo = args.get("modo", "auto")
        if modo not in {"auto", "antiguo", "actual"}:
            raise InvalidInput("Modo inválido. Usa 'auto', 'antiguo' o 'actual'.")
        created = _require_hook(hooks, "create_convert_job")(
            document_path=args["ruta_documento"],
            mode=modo,
            pdf_protect=args.get("proteger_pdf", True),
        )
        _append_log(name, True, f"Conversión {created['id'][:8]} encolada")
        return _text_result({"ok": True, "trabajo": created})

    if name == "estado_trabajo":
        info = _require_hook(hooks, "get_job")(
            args["job_id"],
            include_slots=args.get("incluir_fichas", True),
            include_candidates=args.get("incluir_candidatos", False),
            candidate_limit=args.get("limite_candidatos", 5),
        )
        return _text_result(info)

    if name == "sugerir_asignacion_trabajo":
        picks = _require_hook(hooks, "suggest_job")(args["job_id"], args.get("seleccion_actual") or {})
        _append_log(name, True, f"Sugerencia generada para {args['job_id'][:8]}")
        return _text_result({"ok": True, "picks": picks})

    if name == "exportar_trabajo":
        res = _require_hook(hooks, "export_job")(
            args["job_id"], args["seleccion"], args.get("confirmadas") or {}
        )
        _append_log(name, True, f"Exportación iniciada para {args['job_id'][:8]}")
        return _text_result({"ok": True, **res})

    if name == "importar_trabajo_a_entrenamiento":
        res = _require_hook(hooks, "import_job_training")(args["job_id"])
        _append_log(name, True, f"Importadas {res.get('imported', 0)} muestras de {args['job_id'][:8]}")
        return _text_result({"ok": True, **res})

    if name == "registrar_feedback_decision":
        res = _require_hook(hooks, "record_feedback")(
            args["job_id"],
            int(args["slot_id"]),
            args["photo_id"],
            args.get("guardar_entrenamiento", False),
        )
        _append_log(name, True, f"Feedback en {args['job_id'][:8]} ficha {args['slot_id']}")
        return _text_result({"ok": True, **res})

    if name == "eliminar_trabajo":
        _require_hook(hooks, "delete_job")(args["job_id"])
        _append_log(name, True, f"Trabajo {args['job_id'][:8]} eliminado")
        return _text_result({"ok": True, "eliminado": args["job_id"]})

    if name == "estado_sistema":
        return _text_result(_system_snapshot(hooks))

    if name == "listar_logs_mcp":
        limit = int(args.get("limite", 20))
        return _text_result({"logs": list(reversed(get_mcp_logs()[-limit:]))})

    if name == "obtener_resumen_completo":
        summary = dataset_summary()
        payload = {
            "sistema": _system_snapshot(hooks),
            "modelo": summary,
            "trabajos": hooks["list_jobs"]() if hooks and "list_jobs" in hooks else [],
            "logs_recientes": list(reversed(get_mcp_logs()[-10:])),
        }
        _append_log(name, True, "Resumen completo consultado")
        return _text_result(payload)

    raise InvalidInput(f"Herramienta MCP desconocida: {name}")


def handle_mcp_rpc(message, *, http=False, hooks=None):
    """Procesa un objeto JSON-RPC 2.0 y devuelve la respuesta (o None si es notificación)."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

    req_id = message.get("id")
    method = message.get("method", "")
    params = message.get("params", {})
    if (
        not isinstance(method, str)
        or not isinstance(params, dict)
        or type(req_id) not in (str, int, type(None))
    ):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Solicitud incorrecta"}}
    if method == "tools/call" and req_id is None:
        return None
    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                    "instructions": (
                        "Servidor MCP completo de DocuForma (v2.0). Puedes consultar telemetría (estado_sistema), "
                        "explorar el catálogo (listar_catalogo), inspeccionar fotos (obtener_foto_preview), "
                        "crear/listar/exportar trabajos de clasificación (crear_trabajo_clasificacion, estado_trabajo, "
                        "sugerir_asignacion_trabajo, exportar_trabajo), gestionar el dataset de entrenamiento "
                        "(agregar/editar/eliminar/listar muestras), configurar el horario diario y entrenar o probar modelos."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments", {})
            try:
                result = _call_tool(tool_name, tool_args, http=http, hooks=hooks)
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            except Exception as err:
                reason = (
                    str(err)
                    if isinstance(err, InvalidInput)
                    else "No se pudo completar la acción. Revisa los parámetros y el estado del servidor."
                )
                label = tool_name if any(t["name"] == tool_name for t in TOOLS) else "MCP"
                _append_log(label, False, reason)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": reason}],
                    },
                }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "docuforma://catalogo",
                            "name": "Catálogo de fichas del entrenamiento",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "docuforma://estado-modelo",
                            "name": "Estado del modelo entrenado y dataset",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "docuforma://estado-sistema",
                            "name": "Telemetría en tiempo real (RAM, CPU, carga)",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "docuforma://trabajos",
                            "name": "Lista de trabajos de clasificación/conversión",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "docuforma://horario",
                            "name": "Horario diario de autoentrenamiento",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "docuforma://logs-mcp",
                            "name": "Actividad reciente del servidor MCP",
                            "mimeType": "application/json",
                        },
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri")
            if uri == "docuforma://catalogo":
                payload = get_catalog()
            elif uri == "docuforma://estado-modelo":
                payload = dataset_summary()
            elif uri == "docuforma://estado-sistema":
                payload = _system_snapshot(hooks)
            elif uri == "docuforma://trabajos":
                payload = hooks["list_jobs"]() if hooks and "list_jobs" in hooks else []
            elif uri == "docuforma://horario":
                payload = training_clock.read_schedule()
            elif uri == "docuforma://logs-mcp":
                payload = list(reversed(get_mcp_logs()[-30:]))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Recurso no encontrado: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    ]
                },
            }

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": PROMPTS}}

        if method == "prompts/get":
            pname = params.get("name")
            pargs = params.get("arguments") or {}
            if pname == "entrenar_carpeta_fotos":
                folder = pargs.get("carpeta") or str(DEFAULT_PHOTOS_DIR)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "description": "Flujo de entrenamiento asistido por LLM",
                        "messages": [
                            {
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": (
                                        f"1. Llama a listar_catalogo para conocer las fichas exactas.\n"
                                        f"2. Llama a listar_fotos_disponibles(carpeta={folder!r}, solo_sin_etiquetar=true).\n"
                                        f"3. Inspecciona cada foto con obtener_foto_preview y añade las muestras con "
                                        f"agregar_lote_entrenamiento incluyendo una descripción visual precisa.\n"
                                        f"4. Llama a procesar_entrenamiento(segundo_plano=true) cuando termines "
                                        f"y valida con probar_clasificacion."
                                    ),
                                },
                            }
                        ],
                    },
                }
            if pname == "flujo_completo_informe":
                folder = pargs.get("carpeta") or str(DEFAULT_PHOTOS_DIR)
                motor = pargs.get("motor") or "decider"
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "description": "Flujo completo de clasificación, exportación y aprendizaje",
                        "messages": [
                            {
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": (
                                        f"1. Consulta estado_sistema para confirmar RAM disponible.\n"
                                        f"2. Pide la ruta de la plantilla y llama a crear_trabajo_clasificacion(ruta_documento=<ruta>, carpeta_fotos={folder!r}, motor={motor!r}).\n"
                                        f"3. Consulta estado_trabajo periódicamente hasta que pase a 'review'.\n"
                                        f"4. Llama a sugerir_asignacion_trabajo y revisa las fichas.\n"
                                        f"5. Exporta el informe con exportar_trabajo y solo importa confirmadas con permiso expreso."
                                    ),
                                },
                            }
                        ],
                    },
                }
            if pname == "auditar_y_mejorar_dataset":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "description": "Auditoría y limpieza de muestras del dataset",
                        "messages": [
                            {
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": (
                                        "1. Llama a listar_dataset_entrenamiento(filtro='review').\n"
                                        "2. Inspecciona cada muestra con obtener_muestra_preview y contrasta con listar_catalogo.\n"
                                        "3. Corrige etiquetas con editar_muestra_entrenamiento o elimina inválidas con eliminar_muestra_entrenamiento.\n"
                                        "4. Lanza procesar_entrenamiento(segundo_plano=true) y verifica el estado con estado_modelo."
                                    ),
                                },
                            }
                        ],
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Prompt no encontrado"},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as err:
        logging.error("Error MCP (%s)", type(err).__name__)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": "No se pudo procesar la solicitud."},
        }


def run_stdio():
    """Bucle principal MCP sobre stdin/stdout (newline-delimited JSON-RPC 2.0)."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_mcp_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if os.name == "posix":
        os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    run_stdio()