"""Extracción de pistas fiables desde nombres de archivo y carpetas de origen."""

import json
from pathlib import Path
import re
import unicodedata

UUID_RE = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.I)
HEX_TOKEN_RE = re.compile(r"^(?=.*\d)[0-9a-f]{6,}$|^[0-9a-f]{8,}$", re.I)
CAMERA_PREFIX_RE = re.compile(
    r"^(?:img|dsc|pxl|mvimg|vid|mov|wa|photo|foto|image|imagen|screenshot|captura|dc)$", re.I
)
SECTION_RE = re.compile(r"^\d+(?:\.\d+)+$")
GENERIC_FOLDERS = {
    "imagenes",
    "imagen",
    "images",
    "image",
    "fotos",
    "foto",
    "photos",
    "photo",
    "tmp",
    "temp",
    "origen",
    "uploads",
    "datos",
    "fotos_proyecto",
    "train",
    "val",
    "test",
}

def norm_tokens(text):
    clean = "".join(
        c for c in unicodedata.normalize("NFKD", str(text).casefold()) if not unicodedata.combining(c)
    )
    # Conserva secciones como 1.1.1 o F0.5 antes de tokenizar
    raw_parts = re.split(r"[\s/_\\\-]+", clean)
    tokens = []
    for part in raw_parts:
        part = part.strip(".,;:()[]{}")
        if not part:
            continue
        if SECTION_RE.fullmatch(part):
            tokens.append(part)
        else:
            tokens.extend(re.findall(r"[a-z0-9]+", part))
    return tokens


def _meaningful_tokens(raw_text):
    tokens = []
    for tok in norm_tokens(raw_text):
        if tok in GENERIC_FOLDERS:
            continue
        if HEX_TOKEN_RE.fullmatch(tok) or CAMERA_PREFIX_RE.fullmatch(tok):
            continue
        if tok.isdigit() and len(tok) >= 4:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


def load_name_manifest(path):
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def extract_name_info(disk_path, manifest=None):
    """Analiza nombre y carpeta original de la foto y extrae pistas útiles sin ruido."""
    p = Path(disk_path)
    entry = (manifest or {}).get(str(p.resolve())) or (manifest or {}).get(p.name) or {}
    orig_name = entry.get("name") or p.name
    rel_path = entry.get("relative_path") or ""

    stem = Path(orig_name).stem
    if UUID_RE.fullmatch(stem):
        file_tokens = []
    else:
        file_tokens = _meaningful_tokens(stem)

    if rel_path:
        rel_parts = [part for part in Path(rel_path).parent.parts if part not in {".", ""}]
    else:
        rel_parts = [p.parent.name] if p.parent.name else []
    folder_tokens = []
    for part in rel_parts:
        folder_tokens.extend(_meaningful_tokens(part))

    # Dedup preservando orden
    file_tokens = list(dict.fromkeys(file_tokens))
    folder_tokens = list(dict.fromkeys(folder_tokens))

    # Excluye tokens puramente numéricos cortos si no vienen acompañados de texto o sección
    has_word_file = any(not t.isdigit() for t in file_tokens)
    if not has_word_file:
        file_tokens = [t for t in file_tokens if SECTION_RE.fullmatch(t)]

    has_file_clue = bool(file_tokens)
    has_folder_clue = any(not t.isdigit() for t in folder_tokens)

    expanded_file,expanded_folder=file_tokens,folder_tokens

    file_phrase = " ".join(file_tokens)
    folder_phrase = " ".join(folder_tokens)
    prompt_parts = []
    if has_file_clue:
        prompt_parts.append("Archivo: " + " ".join(expanded_file))
    if has_folder_clue:
        prompt_parts.append("Carpeta: " + " ".join(expanded_folder))

    decider_parts = []
    if has_file_clue:
        decider_parts.append(
            f"Nombre de archivo descriptivo (pista muy fiable si coincide con la foto): «{orig_name}» ({file_phrase})."
        )
    if has_folder_clue:
        decider_parts.append(f"Carpeta de origen: «{folder_phrase}».")

    return {
        "original_name": orig_name,
        "relative_path": rel_path,
        "file_tokens": set(expanded_file),
        "raw_file_tokens": set(file_tokens),
        "folder_tokens": set(expanded_folder),
        "has_file_clue": has_file_clue,
        "has_folder_clue": has_folder_clue,
        "has_clue": has_file_clue or has_folder_clue,
        "prompt_text": ". ".join(prompt_parts),
        "decider_hint": " ".join(decider_parts),
    }


def lexical_slot_score(info, slot):
    """Calcula afinidad léxica [0, 1] dando mayor prioridad a palabras y secciones del archivo."""
    if not info["has_clue"]:
        return 0.0
    slot_tokens = set(norm_tokens(f"{slot.zone} {slot.topic} {slot.title} {slot.detail}"))
    slot_label_tokens = set(norm_tokens(f"{slot.title} {slot.detail}"))
    if not slot_tokens:
        return 0.0

    # El nombre del archivo vale más que la carpeta
    file_hits = info["file_tokens"] & slot_tokens
    label_hits = info["file_tokens"] & slot_label_tokens
    folder_hits = info["folder_tokens"] & slot_tokens

    score = 0.0
    if info["has_file_clue"]:
        # Coincidencia directa con el código de sección (p.ej. 1.1.1) o el rótulo exacto
        sec_tokens = {t for t in info["raw_file_tokens"] if SECTION_RE.fullmatch(t)}
        sec_bonus = 0.35 if (sec_tokens & slot_tokens) else 0.0
        non_num_label = [t for t in slot_label_tokens if not t.isdigit()] or list(slot_label_tokens)
        label_ratio = len(label_hits) / max(1, len(non_num_label))
        file_ratio = len(file_hits) / max(1, min(len(info["raw_file_tokens"]) + 1, 5))
        score += 0.65 * min(1.0, 0.55 * label_ratio + 0.45 * file_ratio + sec_bonus)

    if info["has_folder_clue"]:
        folder_ratio = len(folder_hits) / max(1, min(len(info["folder_tokens"]) + 1, 4))
        score += (0.35 if info["has_file_clue"] else 0.65) * min(1.0, folder_ratio)

    # Penaliza contradicciones explícitas de estado/vista y premia coincidencia exacta de estado
    state_pairs = [
        ({"cerrado", "cerrada", "cerradas", "closed"}, {"abierto", "abierta", "abiertas", "open"}),
        ({"exterior", "externo", "externa"}, {"interior", "interno", "interna"}),
        ({"superior", "arriba"}, {"central", "inferior", "abajo"}),
        ({"central", "medio"}, {"superior", "inferior"}),
        ({"inferior", "abajo"}, {"superior", "central"}),
    ]
    if info["has_file_clue"]:
        ft = info["file_tokens"]
        for group_a, group_b in state_pairs:
            if (ft & group_a) and (slot_label_tokens & group_b):
                score *= 0.45
            elif (ft & group_b) and (slot_label_tokens & group_a):
                score *= 0.45
            elif ((ft & group_a) and (slot_label_tokens & group_a)) or (
                (ft & group_b) and (slot_label_tokens & group_b)
            ):
                score = min(1.0, score + 0.18)

    return min(1.0, score)
