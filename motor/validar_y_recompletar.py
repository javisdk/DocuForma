#!/usr/bin/env python3
"""Bucle iterativo post-Mistral: valida imagen por imagen con el modelo de decisión,
elimina las imágenes descartadas para que Mistral no vuelva a usarlas, recompone
los huecos con las fotos válidas restantes sin repetir, y deja vacías las casillas
para las que no exista foto válida en el lote.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from docx import Document
from scipy.optimize import linear_sum_assignment

from aprendizaje_decision import apply_support
from clasificar_fotos import collect_slots
from decision_visual import LazyDeciderSession, _slot_prompt_label
from fotos_unicas import visual_identities
from nombre_pista import extract_name_info, load_name_manifest

_verify_prompt_label = _slot_prompt_label


def _validate_one(session, sha, img_path, name_hint, target_label, slot_label, res=336):
    # Auditoría estricta imagen por imagen frente a la casilla propuesta por Mistral
    ctx='Comprueba si la imagen representa el elemento descrito por la etiqueta.'
    if name_hint:
        ctx += f"\n{name_hint}"
    match_p, doubt_p, reject_p = session.verify(sha, img_path, res, ctx, target_label)
    valid = (reject_p <= 0.44) and (match_p >= 0.28 or (match_p + 0.38 * doubt_p) >= 0.42)
    tag = f"match={match_p:.2f}, doubt={doubt_p:.2f}, rej={reject_p:.2f}"
    return valid, tag


def _mixtral_assign(scores, identities, locked_slots, banned_identities, exhausted_slots):
    """Ejecuta asignación 1-a-1 de Mistral solo sobre casillas abiertas y fotos no descartadas ni usadas."""
    n_slots = scores.shape[1]
    used_identities = {identities[r] for r in locked_slots.values()}
    open_cols = [c for c in range(n_slots) if c not in locked_slots and c not in exhausted_slots]
    if not open_cols:
        return {}

    groups = {}
    for r, ident in enumerate(identities):
        if ident in used_identities or ident in banned_identities:
            continue
        groups.setdefault(ident, []).append(r)
    if not groups:
        return {}

    group_names = list(groups)
    mat = np.full((len(group_names), len(open_cols)), -1e6, dtype=np.float64)
    best_row = {}
    for g_idx, ident in enumerate(group_names):
        rows = groups[ident]
        for c_pos, col in enumerate(open_cols):
            vals = [(float(scores[r, col]), r) for r in rows]
            sc, r_best = max(vals, key=lambda x: (x[0], -x[1]))
            mat[g_idx, c_pos] = sc if sc > 0.0 else -1e6
            best_row[g_idx, c_pos] = (sc, r_best)

    ri, ci = linear_sum_assignment(mat, maximize=True)
    proposals = {}
    for g_idx, c_pos in zip(ri, ci, strict=True):
        sc, r_best = best_row[g_idx, c_pos]
        if sc > 0.0:
            proposals[open_cols[c_pos]] = (r_best, sc)
    return proposals


def run_validation_loop(plantilla, matriz, hilos=6, nombres_path=None, max_rounds=3, res=336, dedupe=True):
    slots = collect_slots(Document(plantilla))
    target_labels = [_verify_prompt_label(s) for s in slots]
    manifest = load_name_manifest(nombres_path)

    with np.load(matriz, allow_pickle=False) as data:
        use_trained = bool(data.get("usar_entrenamiento", True))
        rutas = list(data["rutas"])
        hashes = list(data["sha256"])
        scores = np.array(data["puntuaciones"], dtype=np.float64, copy=True)
        visual_scores = (
            np.array(data["puntuaciones_visuales"], dtype=np.float64)
            if "puntuaciones_visuales" in data
            else scores.copy()
        )
        rejected = (
            np.array(data["descartadas"], dtype=bool, copy=True)
            if "descartadas" in data
            else np.zeros(scores.shape, dtype=bool)
        )
        resumen_texto = str(data["resumen_texto"]) if "resumen_texto" in data else None

    version = None
    if use_trained:
        version = apply_support(scores, "decider-4b", list(zip(hashes, rutas, strict=True)), slots, hilos)
    n_photos, n_slots = scores.shape
    paths = [Path(r) for r in rutas]
    if dedupe:
        id_map = visual_identities({str(i): p for i, p in enumerate(paths)})
        identities = [id_map[str(i)] for i in range(n_photos)]
    else:
        identities = [str(i) for i in range(n_photos)]

    # Fotos que ya venían rechazadas íntegramente (ej. OOD por texto) no entran en ninguna ronda
    banned_identities = set()
    for r in range(n_photos):
        if bool(np.all(rejected[r])) or float(np.max(scores[r])) <= 0.0:
            banned_identities.add(identities[r])

    locked_slots = {}
    exhausted_slots = set()
    round_logs = []
    eliminated_details = []

    session = LazyDeciderSession(hilos)
    try:
        for ronda in range(1, max_rounds + 1):
            proposals = _mixtral_assign(scores, identities, locked_slots, banned_identities, exhausted_slots)
            if not proposals:
                break
            total_check = len(proposals)
            approved_this_round = 0
            eliminated_this_round = 0

            for step_i, (col, (row_idx, sc)) in enumerate(sorted(proposals.items()), 1):
                img_path = paths[row_idx]
                sha = hashes[row_idx]
                ninfo = extract_name_info(img_path, manifest)
                hint = ninfo["decider_hint"] if ninfo["has_clue"] else ""

                valid, detail = _validate_one(
                    session, sha, img_path, hint, target_labels[col], slots[col].label, res=res
                )
                if valid:
                    locked_slots[col] = row_idx
                    approved_this_round += 1
                else:
                    # Regla estricta: imagen descartada NO se puede volver a usar en Mistral
                    ident = identities[row_idx]
                    banned_identities.add(ident)
                    for r_same, id_same in enumerate(identities):
                        if id_same == ident:
                            scores[r_same, :] = 0.0
                            rejected[r_same, :] = True
                    eliminated_this_round += 1
                    eliminated_details.append(
                        {
                            "ronda": ronda,
                            "recuadro": slots[col].number,
                            "casilla": slots[col].label,
                            "archivo": manifest.get(str(img_path.resolve()), {}).get(
                                "relative_path", img_path.name
                            ),
                            "score_mixtral": round(sc, 4),
                            "motivo": detail,
                        }
                    )

                print(
                    f"VALIDATOR_PROGRESS ronda={ronda}/{max_rounds} item={step_i}/{total_check} "
                    f"aprobadas={len(locked_slots)} eliminadas={len(eliminated_details)}",
                    flush=True,
                )

            round_logs.append(
                {
                    "ronda": ronda,
                    "evaluadas": total_check,
                    "aprobadas": approved_this_round,
                    "eliminadas": eliminated_this_round,
                }
            )
            if len(locked_slots) == n_slots or eliminated_this_round == 0:
                break
    finally:
        session.close()

    # Matriz final limpia: SOLO permanecen válidas las parejas aprobadas; todo lo demás queda descartado/vacío.
    final_scores = np.zeros_like(scores, dtype=np.float32)
    final_rejected = np.ones_like(rejected, dtype=bool)
    for col, row_idx in locked_slots.items():
        final_scores[row_idx, col] = max(0.35, float(scores[row_idx, col]))
        final_rejected[row_idx, col] = False

    summary = {
        "version_aprendida": version,
        "rondas_totales": len(round_logs),
        "casillas_totales": n_slots,
        "casillas_validadas": len(locked_slots),
        "casillas_vacias_finales": n_slots - len(locked_slots),
        "imagenes_eliminadas": len(eliminated_details),
        "rondas": round_logs,
        "ejemplos_eliminadas": eliminated_details[:15],
    }

    payload = {
        "rutas": np.array(rutas),
        "sha256": np.array(hashes),
        "puntuaciones": final_scores,
        "puntuaciones_visuales": visual_scores.astype(np.float32),
        "descartadas": final_rejected,
        "resumen_validacion": json.dumps(summary, ensure_ascii=False),
    }
    if resumen_texto is not None:
        payload["resumen_texto"] = np.array(resumen_texto)

    with tempfile.NamedTemporaryFile(dir=Path(matriz).parent, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, **payload)
        staging = Path(tmp.name)
    staging.replace(matriz)
    print(f"VALIDATOR_DONE {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plantilla", type=Path)
    p.add_argument("matriz", type=Path)
    p.add_argument("hilos", type=int, default=6, nargs="?")
    p.add_argument("--nombres", type=Path)
    p.add_argument("--rondas", type=int, default=3)
    p.add_argument("--resolucion", type=int, default=336)
    p.add_argument("--sin-dedupe", action="store_true")
    args = p.parse_args()
    run_validation_loop(
        args.plantilla,
        args.matriz,
        hilos=args.hilos,
        nombres_path=args.nombres,
        max_rounds=args.rondas,
        res=args.resolucion,
        dedupe=not args.sin_dedupe,
    )


if __name__ == "__main__":
    main()
