#!/usr/bin/env python3
"""Rellena la plantilla con similitud multimodal de Mistral 1B, adaptador entrenado y pistas de nombre."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from docx import Document

from clasificar_fotos import DEFAULT_IMAGES, collect_slots
from rellenar_probables import deliver, inventory
from perfil_documento import DocumentProfile, document_pages, GROUP_WEIGHT, EQUIPMENT_WEIGHT
from entrenar_mistral import (
    MODEL_DIR,
    TrainedModelOverlay,
    encode_images_cached,
    encode_texts,
    unload_mistral,
)
from nombre_pista import extract_name_info, lexical_slot_score, load_name_manifest
from decision_texto import analyze_paths_only


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantilla", type=Path, required=True)
    parser.add_argument("--imagenes", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--modelo", type=Path, default=MODEL_DIR)
    parser.add_argument("--resolucion", type=int, default=336)
    parser.add_argument("--tres-pasos", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--por-grupos", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--perfil-corto", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--pdf-referencia", type=Path, help="PDF con el mismo contenido y recuadros que la plantilla Word"
    )
    parser.add_argument("--hilos", type=int, default=6)
    parser.add_argument("--lote", type=int, default=4)
    parser.add_argument("--peso-familia", type=float, default=GROUP_WEIGHT)
    parser.add_argument("--peso-equipo", type=float, default=EQUIPMENT_WEIGHT)
    parser.add_argument("--peso-entrenamiento", type=float, default=0.35)
    parser.add_argument("--peso-nombre", type=float, default=0.30)
    parser.add_argument("--nombres", type=Path, help="JSON con nombres originales y rutas relativas")
    parser.add_argument("--sin-entrenamiento", action="store_true")
    parser.add_argument(
        "--sin-decision-texto",
        action="store_true",
        help="Desactiva el embudo previo solo-texto por ruta/nombre",
    )
    parser.add_argument("--matriz", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--solo-word", action="store_true")
    parser.add_argument("--mascara", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.salida is None:
        args.salida=args.plantilla.with_name(f"{args.plantilla.stem} - resultado.docx")
    if (
        args.resolucion < 28
        or args.resolucion % 28
        or args.lote < 1
        or args.hilos < 1
        or args.salida.resolve() == args.plantilla.resolve()
        or not all(
            0 <= weight <= 1
            for weight in (args.peso_familia, args.peso_equipo, args.peso_entrenamiento, args.peso_nombre)
        )
    ):
        parser.error("Comprueba resolución (múltiplo de 28), lote, hilos y archivo de salida.")
    args.informe = args.salida.with_suffix(".json")
    photos = inventory(args.imagenes)
    slots = collect_slots(Document(args.plantilla))
    if not slots:
        parser.error("La plantilla Word no contiene recuadros para clasificar.")
    if not photos:
        parser.error("Indica una imagen o una carpeta que contenga imágenes compatibles.")
    pages = []
    if args.pdf_referencia:
        pages = document_pages(args.plantilla, args.pdf_referencia, slots)
    elif not args.matriz and not args.solo_word:
        try:
            pages = document_pages(args.plantilla, None, slots)
        except (ValueError, RuntimeError, subprocess.SubprocessError, OSError) as error:
            print(f"No se pudo asociar la paginación del PDF: {error}", file=sys.stderr)
    profile = DocumentProfile(slots)
    print(
        f"Documento: {len(pages)} páginas, {len(slots)} recuadros, {len(set(profile.labels))} etiquetas.",
        flush=True,
    )

    manifest = load_name_manifest(args.nombres)
    name_infos = {key: extract_name_info(path, manifest) for key, (path, _) in photos.items()}

    # Paso 1: Modelo de decisión SOLO TEXTO (sin imágenes) sobre ruta y nombre de archivo
    text_decisions = {}
    text_summary = None
    if not args.sin_decision_texto:
        print(f"Paso 1 · Embudo SOLO TEXTO analizando nombres y rutas de {len(photos)} fotos...", flush=True)
        text_decisions, text_summary = analyze_paths_only(photos, slots, name_infos, hilos=args.hilos)
        print(
            f"Cascada texto ({text_summary['tiempo_s']}s): {text_summary['descartadas_texto']} descartadas OOD, "
            f"{text_summary['resueltas_texto']} resueltas solo por nombre, "
            f"{text_summary['mistral_subzona']} subzona->Mistral, "
            f"{text_summary['mistral_completo']} completas->Mistral.",
            flush=True,
        )

    # Paso 2: Solo salen a Mistral visual las fotos que no se resolvieron ni descartaron por texto
    mistral_items = []
    for key, (path, digest) in photos.items():
        dec = text_decisions.get(key, {}).get("decision", "MISTRAL_COMPLETO")
        if dec in {"MISTRAL_SUBZONA", "MISTRAL_COMPLETO"}:
            mistral_items.append((digest, path))

    print(
        f"Paso 2 · Mistral INT4 en CPU ({args.resolucion} px) para {len(mistral_items)}/{len(photos)} fotos pendientes.",
        flush=True,
    )

    def text_vectors(texts):
        mapping = encode_texts(texts, args.resolucion, args.hilos, model_path=args.modelo)
        return np.stack([mapping[text] for text in texts])

    def warn_bad_image(path, error):
        print(f"Imagen omitida: {path.name}: {error}", file=sys.stderr)

    vectors = (
        encode_images_cached(
            mistral_items,
            args.resolucion,
            args.hilos,
            args.lote,
            model_path=args.modelo,
            on_bad_image=warn_bad_image,
            progress_cb=lambda msg: print(msg, flush=True),
        )
        if mistral_items
        else {}
    )

    # Conserva las fotos descartadas/resueltas por texto + las codificadas con éxito por Mistral
    valid_photos = {}
    for key, val in photos.items():
        dec = text_decisions.get(key, {}).get("decision", "MISTRAL_COMPLETO")
        if dec in {"DESCARTE_OOD", "CASILLA_EXACTA"} or val[1] in vectors:
            valid_photos[key] = val
    photos = valid_photos
    if not photos:
        parser.error("No se pudo leer ninguna de las imágenes.")

    descriptions = profile.encode(text_vectors)
    desc_norm = descriptions / np.maximum(np.linalg.norm(descriptions, axis=1, keepdims=True), 1e-8)

    clue_keys = [
        key
        for key in photos
        if text_decisions.get(key, {}).get("decision", "MISTRAL_COMPLETO")
        in {"MISTRAL_SUBZONA", "MISTRAL_COMPLETO"}
        and name_infos[key]["has_clue"]
        and name_infos[key]["prompt_text"]
    ]
    name_prompts = [name_infos[key]["prompt_text"] for key in clue_keys]
    name_vecs = (
        encode_texts(name_prompts, args.resolucion, args.hilos, model_path=args.modelo)
        if (name_prompts and args.peso_nombre > 0)
        else {}
    )
    unload_mistral()
    clue_count = sum(1 for info in name_infos.values() if info["has_clue"])
    if clue_count and args.peso_nombre > 0:
        print(
            f"Pistas de nombre/carpeta detectadas en {clue_count}/{len(photos)} fotos (peso={args.peso_nombre:.2f}).",
            flush=True,
        )

    overlay = None if args.sin_entrenamiento or args.peso_entrenamiento <= 0 else TrainedModelOverlay()
    slot_alignment = overlay.build_slot_alignment(slots, descriptions) if (overlay and overlay.active) else None
    if overlay and overlay.active:
        print(
            f"Adaptador entrenado v{overlay.version} activo (peso={args.peso_entrenamiento:.2f}, "
            f"{len(overlay.class_names)} clases).",
            flush=True,
        )

    scores, visual_only_scores, rejected_rows, classifications = {}, {}, {}, {}
    slot_labels = [slot.label for slot in slots]
    for key, (_, digest) in photos.items():
        dec_info = text_decisions.get(key, {})
        dec = dec_info.get("decision", "MISTRAL_COMPLETO")

        if dec == "DESCARTE_OOD":
            zeros = np.zeros(len(slots), dtype=np.float32)
            scores[key] = zeros
            visual_only_scores[key] = zeros
            rejected_rows[key] = np.ones(len(slots), dtype=bool)
            classifications[key] = {"etiquetas_preferidas": [], "origen": "descarte_texto"}
            continue

        if dec == "CASILLA_EXACTA":
            exact_lbl = dec_info.get("exact_label")
            row_s = np.zeros(len(slots), dtype=np.float32)
            rej = np.ones(len(slots), dtype=bool)
            for idx_s, sl_lbl in enumerate(slot_labels):
                if sl_lbl == exact_lbl:
                    row_s[idx_s] = 0.98
                    rej[idx_s] = False
            scores[key] = row_s
            visual_only_scores[key] = row_s
            rejected_rows[key] = rej
            classifications[key] = {
                "etiquetas_preferidas": [{"etiqueta": exact_lbl, "similitud": 0.98}],
                "origen": "resuelta_texto",
            }
            continue

        vector = vectors[digest]
        raw_sim = vector @ descriptions.T
        if overlay and overlay.active:
            cls_vector = overlay.adapt_vector(vector)
            boosted = overlay.boost_scores(
                vector,
                raw_sim,
                descriptions,
                slot_alignment,
                weight=args.peso_entrenamiento,
                adapted=cls_vector,
            )
        else:
            boosted = raw_sim
            cls_vector = vector
        visual_score, audit = profile.classify(cls_vector, boosted, args.peso_familia, args.peso_equipo)
        visual_only_scores[key] = visual_score

        info = name_infos[key]
        if args.peso_nombre > 0 and info["has_clue"]:
            sem_sim = np.zeros(len(slots), dtype=np.float32)
            if info["prompt_text"] in name_vecs:
                nv = name_vecs[info["prompt_text"]]
                nv = nv / max(float(np.linalg.norm(nv)), 1e-8)
                sem_sim = np.clip(nv @ desc_norm.T, 0.0, 1.0)
            lex_sim = np.array([lexical_slot_score(info, slot) for slot in slots], dtype=np.float32)
            name_score = 0.45 * sem_sim + 0.55 * lex_sim
            eff_w = args.peso_nombre if info["has_file_clue"] else args.peso_nombre * 0.65
            final_score = (1.0 - eff_w) * visual_score + eff_w * name_score
        else:
            final_score = visual_score.copy()

        # Prioridad suave a la subzona detectada por texto sin distorsionar aciertos visuales fuertes ni bloquear vacíos
        if dec == "MISTRAL_SUBZONA":
            allowed = set(dec_info.get("allowed_labels") or [])
            if allowed:
                in_subzone = np.array([sl_lbl in allowed for sl_lbl in slot_labels], dtype=bool)
                final_score = np.where(in_subzone, final_score + 0.08, final_score)

        rej = np.zeros(len(slots), dtype=bool)
        scores[key] = np.clip(final_score, 0.01, 1.0)
        rejected_rows[key] = rej
        if not args.matriz:
            classifications[key] = audit

    if args.matriz:
        payload = {
            "rutas": list(scores),
            "usar_entrenamiento": not args.sin_entrenamiento and args.peso_entrenamiento > 0,
            "sha256": [photos[key][1] for key in scores],
            "puntuaciones": np.stack(list(scores.values())),
            "puntuaciones_visuales": np.stack([visual_only_scores[k] for k in scores]),
            "descartadas": np.stack([rejected_rows[k] for k in scores]),
        }
        if text_summary is not None:
            compact_summary = {k: v for k, v in text_summary.items() if k != "por_firma"}
            payload["resumen_texto"] = json.dumps(compact_summary, ensure_ascii=False)
        np.savez_compressed(args.matriz, **payload)
        return
    details = {
        "dispositivo": "cpu",
        "resolucion_px": args.resolucion,
        "peso_carpetas": 0.0,
        "etapas": ["Etiqueta del recuadro", "Pista de nombre/carpeta"],
        "pdf_referencia": str(args.pdf_referencia.resolve()) if args.pdf_referencia else None,
        "paginas_analizadas": pages,
        "clasificacion_por_foto": classifications,
    }
    page_by_slot = {slot: page["pagina"] for page in pages for slot in page["recuadros"]}
    audit = {
        slot.number: {
            "pagina_del_pdf_analizado": page_by_slot.get(slot.number),
            "descripcion_enviada_a_mistral": " · ".join(field["texto"] for field in fields),
            "entradas_literales_con_pesos": fields,
            "grupo_de_ficha": slot.topic or slot.zone,
            "equipo_de_ficha": slot.title,
        }
        for slot, fields in zip(slots, profile.fields, strict=True)
    }
    deliver(
        args,
        slots,
        photos,
        scores,
        "Mistral Multimodal Embed 1B",
        "puntuacion_documento",
        details=details,
        audit_by_slot=audit,
        show_classification_text=False,
        allow_partial=True,
    )


if __name__ == "__main__":
    main()
