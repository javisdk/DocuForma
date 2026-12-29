"""Instantánea de lectura del almacén JSON, invalidada al reemplazar sus archivos."""

from functools import lru_cache
import time
from threading import RLock

from flask import abort, request
import entrenar_mistral as engine
from guard import number, string

_lock = RLock()
_PUBLIC = (
    "id",
    "filename",
    "label",
    "zone",
    "topic",
    "detail",
    "description",
    "source",
    "created_at",
    "updated_at",
    "trained_in_version",
    "catalog_review",
    "catalog_guidance",
)


def public_sample(sample):
    return {
        **{k: sample[k] for k in _PUBLIC if k in sample},
        "preview_url": f"/api/training/photos/{sample['id']}",
    }


def _version(path):
    try:
        stat = path.stat()
        return path, stat.st_ino, stat.st_mtime_ns
    except FileNotFoundError:
        return None


def snapshot():
    paths = (
        engine.DATASET_FILE,
        engine.META_FILE,
        engine.CHECKPOINT_FILE,
        engine.DECISION_FILE,
        engine.HISTORY_FILE,
        engine.PHOTOS_DIR,
    )
    with _lock:
        return _read(tuple(_version(p) for p in paths), int(time.monotonic() // 90))


@lru_cache(maxsize=1)
def _read(version, interval):
    data = engine.load_dataset()
    eligible_samples = list(engine.training_subset(data["samples"]))
    summary = engine.dataset_summary(data, eligible=eligible_samples)
    samples = {s["id"]: s for s in reversed(data["samples"])}
    model = summary["model"]
    eligible = {s["id"] for s in eligible_samples}
    rows = []
    for key, sample in samples.items():
        row = public_sample(sample)
        if key not in eligible:
            row["catalog_review"] = (
                row.get("catalog_review") or "Comprueba la imagen o las etiquetas duplicadas."
            )
        if (
            not summary["training_complete"]
            or sample.get("trained_in_version") != model.get("version")
            or key not in eligible
        ):
            row["trained_in_version"] = None
        rows.append(row)
    summary["review_samples"] = len(rows) - len(eligible)
    return summary, samples, rows


def training_page(job):
    summary, _, rows = snapshot()
    args = request.args
    brief = args.get("brief", "0")
    if brief not in ("0", "1"):
        abort(400)
    if brief == "1":
        if len(args) != 1:
            abort(400)
        return {"summary": summary, "job": job}
    offset = number(args.get("offset", 0), 0, 10000000)
    # La consulta sin parámetros mantiene el contrato de los clientes anteriores.
    limit = number(args.get("limit", 48), 1, 200) if args else len(rows)
    query = string(args.get("q", ""), 128).casefold()
    category = args.get("filter", "all")
    filters = {
        "all": lambda s: True,
        "review": lambda s: s.get("catalog_review"),
        "pending": lambda s: not (s.get("trained_in_version") or s.get("catalog_review")),
        "trained": lambda s: s.get("trained_in_version"),
        "mcp": lambda s: s.get("source") == "mcp",
        "manual": lambda s: s.get("source") != "mcp",
    }
    if category not in filters:
        abort(400)
    names = ("label", "zone", "topic", "detail", "filename", "description")
    hits = [
        s
        for s in rows
        if filters[category](s)
        and (not query or query in " ".join(str(s.get(k, "")) for k in names).casefold())
    ]
    return {
        "summary": summary,
        "samples": hits[offset : offset + limit],
        "total": len(hits),
        "offset": offset,
        "catalog": engine.get_catalog() if not offset else [],
        "job": job,
    }
