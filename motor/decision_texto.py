"""Compara nombres con las etiquetas del documento sin descartar imágenes."""

from collections import Counter
from pathlib import Path
from time import monotonic
from catalogo_capturas import key


def analyze_paths_only(photos, slots, name_infos, hilos=8):
    start = monotonic()
    choices = {}
    for slot in slots:
        choices.setdefault(key(slot.label), set()).add(slot.label)
    names = {
        k: key(Path(name_infos[k].get("original_name") or path.name).stem) for k, (path, _) in photos.items()
    }
    counts = Counter(names.values())
    results = {}
    for k, name in names.items():
        matches = choices.get(name, set())
        exact = next(iter(matches)) if name and len(matches) == 1 and counts[name] == 1 else None
        results[k] = {
            "decision": "CASILLA_EXACTA" if exact else "MISTRAL_COMPLETO",
            "exact_label": exact,
            "allowed_labels": [],
            "reason": "Título exacto" if exact else "Comparación visual",
        }
    solved = sum(bool(v["exact_label"]) for v in results.values())
    return results, {
        "tiempo_s": round(monotonic() - start, 3),
        "total_fotos": len(photos),
        "descartadas_texto": 0,
        "resueltas_texto": solved,
        "mistral_subzona": 0,
        "mistral_completo": len(photos) - solved,
    }
