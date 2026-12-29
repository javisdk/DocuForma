#!/usr/bin/env python3
"""Utilidades de inventario de imágenes, asignación global y exportación a Word y PDF."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from clasificar_fotos import EXTENSIONS
from fotos_unicas import visual_identities
from repartir_fotos import export


def make_pdf(docx):
    override = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/soffice"
    soffice = str(override) if override.is_file() else shutil.which("soffice")
    if not soffice:
        raise RuntimeError("Hace falta LibreOffice para exportar el PDF.")
    with tempfile.TemporaryDirectory(prefix="docuforma-pdf-") as temporary:
        root = Path(temporary)
        subprocess.run(
            [
                soffice,
                f"-env:UserInstallation={(root / 'profile').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                temporary,
                str(docx.resolve()),
            ],
            check=True,
            timeout=180,
            capture_output=True,
        )
        built = root / docx.with_suffix(".pdf").name
        if not built.is_file() or built.stat().st_size == 0:
            raise RuntimeError("No se generó el PDF.")
        target = docx.with_suffix(".pdf")
        temp = target.with_name(target.name + ".tmp")
        shutil.copyfile(built, temp)
        temp.replace(target)


def inventory(root):
    paths = [root] if root.is_file() else root.rglob("*")
    images = sorted({path.resolve() for path in paths if path.is_file() and path.suffix.lower() in EXTENSIONS})
    result = {}
    for path in images:
        with path.open("rb") as source:
            result[str(path)] = (path, hashlib.file_digest(source, "sha256").hexdigest())
    return result


def deliver(
    args,
    slots,
    photos,
    report_rows,
    engine,
    score_field,
    route_hints=None,
    details=None,
    audit_by_slot=None,
    show_classification_text=False,
    allow_partial=False,
):
    uses_routes = route_hints is not None
    route_hints = route_hints or {}
    audit_by_slot = audit_by_slot or {}
    identity = visual_identities({key: path for key, (path, _) in photos.items() if key in report_rows})
    groups = defaultdict(list)
    for key, ident in identity.items():
        groups[ident].append(key)
    if not allow_partial and len(groups) < len(slots):
        raise ValueError(f"Hay {len(groups)} fotos distintas para {len(slots)} casillas.")
    assignment_scores = np.zeros((len(groups), len(slots)), dtype=np.float64)
    group_names = list(groups)
    best_source = {}
    for group_index, group_id in enumerate(group_names):
        for slot_index in range(len(slots)):
            choices = [(float(report_rows[name][slot_index]), name) for name in groups[group_id]]
            score, name = max(choices, key=lambda x: (x[0], x[1]))
            assignment_scores[group_index, slot_index] = score
            best_source[group_index, slot_index] = name
    photo_indexes, slot_indexes = linear_sum_assignment(assignment_scores, maximize=True)
    if len(slot_indexes) != min(len(slots), len(groups)):
        raise RuntimeError("No se pudo asignar una fotografía única a cada casilla.")

    picks, chosen_rows = [], []
    for photo_index, slot_index in zip(photo_indexes, slot_indexes, strict=True):
        name = best_source[photo_index, slot_index]
        p = float(report_rows[name][slot_index])
        alternatives = np.delete(assignment_scores[:, slot_index], photo_index)
        rank = 1 + int(np.count_nonzero(alternatives > p))
        slot = slots[slot_index]
        pick = {
            "recuadro": slot.number,
            "archivo": name,
            "ruta_absoluta": str(photos[name][0]),
            "nivel": "asignación forzada",
            score_field: round(p, 6),
            "rango_para_esta_ficha": rank,
            "ruta_relevante": bool(route_hints.get(name)),
            "ruta_pasada_como_pista": route_hints.get(name),
        }
        if show_classification_text:
            prompt = audit_by_slot[slot.number]["descripcion_enviada_a_mistral"]
            pick["texto_clasificacion"] = f"Mistral · Texto de clasificación: {prompt}"
            group = audit_by_slot[slot.number].get("grupo_de_ficha")
            if group:
                pick["texto_clasificacion"] += f"\nGrupo de la ficha: {group}"
            equipment = audit_by_slot[slot.number].get("equipo_de_ficha")
            if equipment:
                pick["texto_clasificacion"] += f" | Equipo de la ficha: {equipment}"

        picks.append(pick)
        public_pick = {**pick, "archivo": photos[name][0].name}
        chosen_rows.append(
            {
                "recuadro": slot.number,
                "zona": slot.zone,
                "tema": slot.topic,
                "titulo": slot.title,
                "subtitulo": slot.detail,
                "pauta": slot.guidance,
                **public_pick,
                **audit_by_slot.get(slot.number, {}),
            }
        )
    picks.sort(key=lambda x: x["recuadro"])
    if len({identity[p["archivo"]] for p in picks}) != len(picks):
        raise RuntimeError("La asignación intentó repetir una identidad visual.")

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    export_args = argparse.Namespace(plantilla=args.plantilla, salida=args.salida, mascara=args.mascara)
    export(export_args, photos, picks, identities=identity)
    if args.mascara:
        export(export_args, photos, picks, masked=True, identities=identity)
    result = {
        "modelo": engine,
        "modo": "asignación global sin repeticiones ni umbral mínimo",
        "casillas": len(slots),
        "asignadas": len(picks),
        "fotos_disponibles": len(photos),
        "identidades_visuales": len(groups),
        "fotos_duplicadas_excluidas": len(photos) - len(groups),
        "rutas_evaluadas": len(photos) if uses_routes else 0,
        "rutas_con_pista": len(route_hints),
        "rutas": str(args.informe_rutas) if uses_routes and hasattr(args, "informe_rutas") else None,
        "word": str(args.salida.resolve()),
        "pdf": None if args.solo_word else str(args.salida.with_suffix(".pdf").resolve()),
        "criterio": "maximiza la suma de las puntuaciones de similitud o clasificación, sujeto a una imagen distinta por casilla",
        "asignaciones": chosen_rows,
        **(details or {}),
    }
    args.informe.parent.mkdir(parents=True, exist_ok=True)
    args.informe.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if not args.solo_word:
        make_pdf(args.salida)
    print(
        f"Asignadas {len(picks)}/{len(slots)} casillas con {len(picks)} fotos distintas. "
        f"Rutas relevantes: {len(route_hints)}. Word: {args.salida}.",
        flush=True,
    )
