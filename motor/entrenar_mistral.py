#!/usr/bin/env python3
"""Motor de entrenamiento incremental (adaptador contrastivo + prototipos) sobre Mistral Multimodal Embed 1B."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import os
import shutil
import logging
import sys
import tempfile
import threading
import unicodedata
from uuid import uuid4

import numpy as np
from PIL import Image
from clasificar_fotos import EXTENSIONS, PROJECT_ROOT, Slot, collect_slots, read_photo
from catalogo_capturas import canonical_info, class_label, slot_order, stored_class_label
from file_lock import exclusive_file_lock
from aprendizaje_decision import DECIDERS, NAMES, read_head, train_heads

ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "modelos" / "mistral-multimodal-embed-1b"
CACHE_DIR = PROJECT_ROOT / "modelos" / ".cache-mistral"
TRAIN_DIR = Path(os.environ.get("DOCUFORMA_TRAIN_DIR") or PROJECT_ROOT / "datos" / "entrenamiento").resolve()
PHOTOS_DIR = TRAIN_DIR / "fotos"
DATASET_FILE = TRAIN_DIR / "dataset.json"
CHECKPOINT_FILE = TRAIN_DIR / "modelo_activo.pt"
DECISION_FILE = TRAIN_DIR / "decisiones_activas.npz"
META_FILE = TRAIN_DIR / "modelo_activo.json"
HISTORY_FILE = TRAIN_DIR / "historial.json"
_LOCK = threading.RLock()
_EMBEDDER_CACHE = {}
CATALOG_VERSION = 3


def to_stored_image_path(path):
    """Guarda la ruta relativa al proyecto para que la carpeta sea 100% portable."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def resolve_sample_image(sample_or_path):
    """Resuelve la ruta de imagen de una muestra aunque el proyecto se haya movido de directorio."""
    raw = sample_or_path.get("image_path", "") if isinstance(sample_or_path, dict) else str(sample_or_path)
    p = Path(raw)
    # Los ficheros del almacén son planos y se nombran por hash.
    # No se confía en rutas absolutas guardadas en un conjunto importado.
    candidate = PHOTOS_DIR / p.name
    if candidate.is_symlink() or p.name in {"", ".", ".."}:
        raise ValueError("Ruta de imagen fuera del almacén.")
    return candidate


@contextmanager
def dataset_transaction():
    ensure_dirs()
    with _LOCK, exclusive_file_lock(TRAIN_DIR / ".dataset.lock"):
        yield


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm_label(text):
    if not text:
        return ""
    clean = unicodedata.normalize("NFKC", str(text)).casefold()
    return ' '.join(clean.split())


def ensure_dirs():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    ensure_dirs()
    with _LOCK:
        if not DATASET_FILE.is_file():
            return {"version": 1, "samples": []}
        try:
            data = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError("El dataset de entrenamiento contiene JSON inválido.") from error
        if not isinstance(data, dict) or not isinstance(data.get("samples", []), list):
            raise ValueError("La estructura del dataset de entrenamiento no es válida.")
        data.setdefault("version", 1)
        data.setdefault("samples", [])
        return data


def save_dataset(data):
    ensure_dirs()
    with _LOCK:
        with tempfile.NamedTemporaryFile(
            "w", dir=TRAIN_DIR, suffix=".json", delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            staging = Path(tmp.name)
        staging.replace(DATASET_FILE)


def load_model_meta():
    ensure_dirs()
    if not META_FILE.is_file():
        return {
            "active": False,
            "version": 0,
            "trained_at": None,
            "num_samples": 0,
            "num_classes": 0,
            "classes": [],
            "metrics": {},
            "resolution": 336,
            "source": None,
        }
    try:
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        if meta.get("catalog_version") != CATALOG_VERSION:
            meta["active"] = False
        return meta
    except json.JSONDecodeError:
        return {"active": False, "version": 0, "num_samples": 0, "num_classes": 0, "classes": [], "metrics": {}}


def load_history():
    ensure_dirs()
    if not HISTORY_FILE.is_file():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save_json(path, payload):
    ensure_dirs()
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        staging = Path(tmp.name)
    staging.replace(path)


def get_catalog(template_path=None):
    """Catálogo dinámico derivado de las etiquetas conocidas por el conjunto local."""
    del template_path  # Compatibilidad con clientes antiguos; no se necesita plantilla.
    samples = load_dataset().get("samples", [])
    catalog = {}
    for sample in samples:
        label = " ".join(str(sample.get("label", "")).split()).strip()
        if not label:
            continue
        identity = norm_label(label)
        entry = catalog.setdefault(identity, {
            "id": len(catalog) + 1,
            "zone": str(sample.get("zone", "")),
            "topic": str(sample.get("topic", "")),
            "title": label,
            "detail": str(sample.get("detail", "")),
            "guidance": "",
            "label": label,
        })
        if not entry["zone"]:
            entry["zone"] = str(sample.get("zone", ""))
        if not entry["topic"]:
            entry["topic"] = str(sample.get("topic", ""))
    return list(catalog.values())


def _catalog_slots(catalog):
    """Adapta etiquetas dinámicas a la interfaz de Slot que consume la inferencia."""
    return [
        Slot(i, item["zone"], item["topic"], item["label"], item["guidance"], "", None, 0, 0)
        for i, item in enumerate(catalog, 1)
    ]


def ingest_image(source_path, original_name=None, *, created=None):
    """Copies an image into the training photo vault keyed by sha256."""
    ensure_dirs()
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {src}")
    suffix = src.suffix.lower() or ".jpg"
    if suffix not in EXTENSIONS:
        raise ValueError(f"Formato de imagen no compatible: {src.name}")
    try:
        read_photo(src)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError(f"No se pudo leer la imagen {src.name}: {error}") from error
    with src.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    dest = PHOTOS_DIR / f"{digest}{suffix}"
    if not dest.is_file():
        with tempfile.NamedTemporaryFile(dir=PHOTOS_DIR, suffix=suffix, delete=False) as tmp:
            with src.open("rb") as stream:
                shutil.copyfileobj(stream, tmp)
            staging = Path(tmp.name)
        staging.replace(dest)
        if created is not None:
            created.append(dest)
    return dest, digest, (original_name or src.name)


def add_sample(
    image_path,
    label,
    *,
    zone="",
    topic="",
    detail="",
    description="",
    source="web",
    original_name=None,
    review_ref=None,
):
    return add_samples(
        [
            dict(
                image_path=image_path,
                label=label,
                zone=zone,
                topic=topic,
                detail=detail,
                description=description,
                source=source,
                original_name=original_name,
                review_ref=review_ref,
            )
        ]
    )[0]


def add_samples(items):
    """Una sola publicación del índice por lote, también para los clientes MCP."""
    if not items:
        return []
    with dataset_transaction():
        data = load_dataset()
        created = []
        try:
            added = [_upsert_sample(data, created, **item) for item in items]
            data["samples"].sort(
                key=lambda s: (
                    slot_order(s.get("label", ""), s.get("detail", "")),
                    s.get("created_at", ""),
                    s.get("filename", ""),
                )
            )
            save_dataset(data)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return added


def _upsert_sample(
    data,
    created,
    image_path,
    label,
    *,
    zone="",
    topic="",
    detail="",
    description="",
    source="web",
    original_name=None,
    review_ref=None,
):
    label = " ".join(str(label or "").split()).strip()
    if not label:
        raise ValueError("Debes indicar una etiqueta o título de ficha para la imagen.")
    canon = canonical_info(label, detail)
    if canon:
        label = canon["label"]
        zone = zone or canon["zone"]
        topic = topic or canon["topic"]
        detail = canon["detail"]
    stored_path, digest, filename = ingest_image(image_path, original_name=original_name, created=created)
    stored_rel = to_stored_image_path(stored_path)
    existing = next(
        (s for s in data["samples"] if s["sha256"] == digest and norm_label(s["label"]) == norm_label(label)),
        None,
    )
    if (
        review_ref
        and existing
        and review_ref in existing.get("review_refs", [])
        and not existing.get("catalog_review")
    ):
        return existing
    if review_ref:
        for other in data["samples"][:]:
            refs = other.get("review_refs", [])
            if review_ref not in refs:
                continue
            refs.remove(review_ref)
            if not refs and other is not existing and other.get("review_only"):
                data["samples"].remove(other)
    if existing:
        existing["image_path"] = stored_rel
        existing["label"] = label
        existing["zone"] = zone or existing.get("zone", "")
        existing["topic"] = topic or existing.get("topic", "")
        existing["detail"] = detail if canon else (detail or existing.get("detail", ""))
        if description:
            existing["description"] = description
        existing["source"] = source
        existing["updated_at"] = _now()
        # Otro informe con la misma foto y etiqueta no requiere volver a entrenar.
        if not review_ref or existing.get("catalog_review"):
            existing["trained_in_version"] = None
        sample = existing
    else:
        sample = {
            "id": uuid4().hex[:12],
            "image_path": stored_rel,
            "filename": filename,
            "sha256": digest,
            "label": label,
            "zone": zone.strip(),
            "topic": topic.strip(),
            "detail": detail.strip(),
            "description": description.strip(),
            "source": source,
            "created_at": _now(),
            "trained_in_version": None,
        }
        data["samples"].append(sample)
    if review_ref:
        sample.setdefault("review_refs", []).append(review_ref)
        if not existing:
            sample["review_only"] = True
    else:
        sample.pop("review_only", None)
    sample.pop("catalog_review", None)
    return sample


def update_sample(sample_id, *, label=None, zone=None, topic=None, detail=None, description=None):
    with dataset_transaction():
        data = load_dataset()
        sample = next((s for s in data["samples"] if s["id"] == sample_id), None)
        if not sample:
            raise KeyError(f"Muestra no encontrada: {sample_id}")
        if label is not None:
            clean = " ".join(str(label).split()).strip()
            if not clean:
                raise ValueError("La etiqueta no puede estar vacía.")
            canon = canonical_info(clean, detail or "")
            sample["label"] = canon["label"] if canon else clean
            if canon:
                sample["zone"] = canon["zone"]
                sample["topic"] = canon["topic"]
                sample["detail"] = canon["detail"]
            sample.pop("catalog_review", None)
        if zone is not None:
            sample["zone"] = zone.strip()
        if topic is not None:
            sample["topic"] = topic.strip()
        if detail is not None:
            sample["detail"] = detail.strip()
        if description is not None:
            sample["description"] = description.strip()
            sample.pop("catalog_guidance", None)
        sample["updated_at"] = _now()
        sample["trained_in_version"] = None
        data["samples"].sort(
            key=lambda s: (
                slot_order(s.get("label", ""), s.get("detail", "")),
                s.get("created_at", ""),
                s.get("filename", ""),
            )
        )
        save_dataset(data)
        return sample


def delete_sample(sample_id):
    with dataset_transaction():
        data = load_dataset()
        before = len(data["samples"])
        data["samples"] = [s for s in data["samples"] if s["id"] != sample_id]
        if len(data["samples"]) == before:
            raise KeyError(f"Muestra no encontrada: {sample_id}")
        save_dataset(data)
        return True


def training_subset(samples):
    labels = defaultdict(set)
    for sample in samples:
        if not sample.get("catalog_review"):
            labels[sample["sha256"]].add(norm_label(sample["label"]))
    seen = set()
    for sample in samples:
        digest = sample["sha256"]
        if sample.get("catalog_review") or len(labels[digest]) != 1 or digest in seen:
            continue
        if resolve_sample_image(sample).is_file():
            seen.add(digest)
            yield sample


def dataset_summary(data=None, *, eligible=None):
    if data is None:
        data = load_dataset()
    meta = load_model_meta()
    trained = {"mistral": bool(meta.get("active") and CHECKPOINT_FILE.is_file())}
    trained.update({model: read_head(DECISION_FILE, meta, model) is not None for model in DECIDERS})
    complete = all(trained.values())
    samples = data["samples"]
    by_label = defaultdict(int)
    pending = 0
    for s in training_subset(samples) if eligible is None else eligible:
        by_label[s["label"]] += 1
        if s.get("trained_in_version") != meta.get("version") or not complete:
            pending += 1
    return {
        "total_samples": len(samples),
        "unique_labels": len(by_label),
        "pending_samples": pending,
        "review_samples": sum(bool(s.get("catalog_review")) for s in samples),
        "by_label": dict(sorted(by_label.items(), key=lambda kv: (-kv[1], kv[0]))),
        "model": meta,
        "training_complete": complete,
        "models": [{"id": name, "name": label, "active": trained[name]} for name, label in NAMES.items()],
        "history": load_history()[-10:],
    }


def __getattr__(name):
    # Compatibilidad con los scripts que importaban el adaptador desde este módulo.
    if name == "ResidualAdapter":
        from adaptador import ResidualAdapter

        return ResidualAdapter
    raise AttributeError(name)


_MODEL_LOCK = threading.RLock()


def _get_mistral(resolution=336, threads=6, model_path=MODEL_DIR):
    with _MODEL_LOCK:
        return _load_mistral(resolution, threads, model_path)


def _load_mistral(resolution=336, threads=6, model_path=MODEL_DIR):
    import torch

    device = "cpu"
    dtype = torch.float32
    model_path = Path(model_path).resolve()
    key = (str(model_path), resolution, device, "int4")
    if key not in _EMBEDDER_CACHE:
        # La distribución CPU no usa las extensiones CUDA de TorchAO.
        if torch.version.cuda is None:
            os.environ.setdefault("TORCHAO_FORCE_SKIP_LOADING_SO_FILES", "1")
        from transformers import AutoImageProcessor, AutoTokenizer
        from cuantizacion_mistral import cargar_mistral_4bit

        torch.set_num_threads(max(1, int(threads)))
        local = dict(trust_remote_code=True, local_files_only=True)
        embedder = cargar_mistral_4bit(model_path)
        processor = AutoImageProcessor.from_pretrained(str(model_path), size=resolution, **local)
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), **local)
        _EMBEDDER_CACHE.clear()
        _EMBEDDER_CACHE[key] = (embedder, processor, tokenizer, device, dtype)
    return _EMBEDDER_CACHE[key]


def unload_mistral():
    """Descarga Mistral 1B de caché y devuelve memoria libre al sistema."""
    with _MODEL_LOCK:
        _EMBEDDER_CACHE.clear()
    gc.collect()
    try:
        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def encode_images_cached(
    items, resolution=336, threads=6, batch_size=4, progress_cb=None, model_path=MODEL_DIR, on_bad_image=None
):
    """Extrae una vez cada vector y recupera las entradas de caché dañadas."""
    model_path = Path(model_path).resolve()
    cache = CACHE_DIR / f"{model_path.name}-{resolution}-cpu-torch.float32"
    if model_path != MODEL_DIR.resolve():
        model_key = hashlib.sha256(str(model_path).encode()).hexdigest()[:16]
        cache = cache.with_name(f"{cache.name}-{model_key}")
    cache.mkdir(parents=True, exist_ok=True)
    vectors = {}
    pending = {}
    for digest, path in items:
        if digest in vectors or digest in pending:
            continue
        try:
            vec = np.load(cache / f"{digest}.npy", allow_pickle=False)
            if vec.shape == (1024,) and np.isfinite(vec).all() and np.any(vec):
                vectors[digest] = vec.astype(np.float32, copy=False)
                continue
        except (OSError, ValueError, EOFError, AttributeError, TypeError):
            pass
        pending[digest] = Path(path)
    if not pending:
        return vectors

    import torch

    embedder, processor, _, device, dtype = _get_mistral(resolution, threads, model_path)
    items = list(pending.items())
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            images, digests = [], []
            for digest, path in batch:
                try:
                    image = read_photo(path)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    if on_bad_image is None:
                        raise ValueError(f"No se pudo leer la imagen {path.name}: {error}") from error
                    on_bad_image(path, error)
                    continue
                images.append(image)
                digests.append(digest)
            if images:
                pixels = [v.to(device=device, dtype=dtype) for v in processor(images)["pixel_values"]]
                feats = embedder.get_image_features(pixels).float().cpu().numpy()
                for digest, vec in zip(digests, feats, strict=True):
                    vectors[digest] = vec
                    with tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as tmp:
                        staging = Path(tmp.name)
                        np.save(tmp, vec, allow_pickle=False)
                    staging.replace(cache / f"{digest}.npy")
            if progress_cb:
                progress_cb(f"Extrayendo vectores visuales ({start + len(batch)}/{len(items)})…")
    return vectors


def encode_texts(texts, resolution=336, threads=6, model_path=MODEL_DIR):
    unique = list(dict.fromkeys(texts))
    if not unique:
        return {}
    import torch

    embedder, _, tokenizer, device, _ = _get_mistral(resolution, threads, model_path)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(unique), 16):
            tokens = tokenizer(
                unique[start : start + 16], padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            feats = embedder.get_text_features(tokens.input_ids, tokens.attention_mask).float().cpu().numpy()
            chunks.append(feats)
    mat = np.concatenate(chunks)
    return dict(zip(unique, mat, strict=True))


def _sample_text(sample):
    return stored_class_label(sample["label"])


def train_adapter(resolution=336, threads=6, epochs=80, lr=2e-3, source="web", progress_cb=None):
    """Publica una versión del modelo a la vez, también si se usa la web y MCP."""
    ensure_dirs()
    try:
        with exclusive_file_lock(TRAIN_DIR / ".training.lock", blocking=False):
            return _train_adapter(resolution, threads, epochs, lr, source, progress_cb)
    except BlockingIOError as error:
        raise RuntimeError("Ya hay un entrenamiento en curso.") from error
    finally:
        unload_mistral()


def _train_adapter(resolution, threads, epochs, lr, source, progress_cb):
    ensure_dirs()
    data = load_dataset()
    samples = list(training_subset(data["samples"]))
    if not samples:
        raise ValueError(
            "No hay muestras válidas en el dataset de entrenamiento. Añade fotos etiquetadas primero."
        )

    report = progress_cb
    if report:

        def progress_cb(msg):
            report(f"1 de 3 · Mistral · {msg}")

        progress_cb(f"Preparando {len(samples)} fotos…")

    omitted = []
    img_vecs = encode_images_cached(
        [(s["sha256"], resolve_sample_image(s)) for s in samples],
        resolution=resolution,
        threads=threads,
        progress_cb=progress_cb,
        on_bad_image=lambda path, error: omitted.append(path.name),
    )
    samples = [s for s in samples if s["sha256"] in img_vecs]
    if not samples:
        raise ValueError("No se pudo leer ninguna muestra del dataset.")
    if omitted and progress_cb:
        progress_cb(f"Se omitieron {len(omitted)} archivos dañados.")

    sample_texts = [_sample_text(sample) for sample in samples]
    class_names = list(dict.fromkeys(sample_texts))
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    if progress_cb:
        progress_cb("Codificando etiquetas con Mistral 1B…")
    txt_map = encode_texts(class_names, resolution=resolution, threads=threads)
    unload_mistral()

    X_np = np.stack([img_vecs[s["sha256"]] for s in samples]).astype(np.float32)
    X_np = X_np / np.maximum(np.linalg.norm(X_np, axis=1, keepdims=True), 1e-8)
    y_np = np.array([class_to_idx[label] for label in sample_texts], dtype=np.int64)
    C_txt_np = np.stack([txt_map[label] for label in class_names]).astype(np.float32)
    C_txt_np /= np.maximum(np.linalg.norm(C_txt_np, axis=1, keepdims=True), 1e-8)
    S_txt_np = C_txt_np[y_np]

    # Métrica base (antes del entrenamiento)
    base_logits = X_np @ C_txt_np.T
    base_top1 = float((base_logits.argmax(axis=1) == y_np).mean()) if len(class_names) > 1 else 1.0

    # Entrenamiento del adaptador en PyTorch
    if progress_cb:
        progress_cb("Entrenando adaptador contrastivo y prototipos visuales…")

    import torch
    import torch.nn.functional as F
    from adaptador import ResidualAdapter

    torch.manual_seed(42)
    torch.set_num_threads(max(1, int(threads)))
    adapter = ResidualAdapter(dim=X_np.shape[1], hidden=256, dropout=0.15)
    X_t = torch.from_numpy(X_np)
    y_t = torch.from_numpy(y_np)
    C_txt_t = torch.from_numpy(C_txt_np)
    S_txt_t = torch.from_numpy(S_txt_np)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    temperature = 0.07
    initial_loss = None
    final_loss = 0.0

    adapter.train()
    num_classes = len(class_names)
    for epoch in range(epochs):
        optimizer.zero_grad()
        proj = adapter(X_t)
        # 1) Alineación directa con el texto enriquecido de la muestra
        cos_align = 1.0 - (proj * S_txt_t).sum(dim=-1).mean()
        # 2) Pérdida contrastiva contra todas las clases
        if num_classes > 1:
            logits = (proj @ C_txt_t.T) / temperature
            ce_loss = F.cross_entropy(logits, y_t)
            loss = ce_loss + 0.35 * cos_align
        else:
            loss = cos_align
        # Regularización suave para no olvidar el espacio base de Mistral
        anchor = 1.0 - (proj * X_t).sum(dim=-1).mean()
        loss = loss + 0.12 * anchor
        loss.backward()
        optimizer.step()
        val = float(loss.item())
        if initial_loss is None:
            initial_loss = val
        final_loss = val

    adapter.eval()
    with torch.inference_mode():
        adapted_X = adapter(X_t).cpu().numpy()

    # Prototipos visuales por clase (en el espacio adaptado)
    prototypes = []
    class_counts = []
    class_sums = []
    for idx in range(num_classes):
        members = adapted_X[y_np == idx]
        total = members.sum(axis=0)
        class_sums.append(total)
        proto = total / max(float(np.linalg.norm(total)), 1e-8)
        prototypes.append(proto)
        class_counts.append(int(len(members)))
    prototypes_np = np.stack(prototypes).astype(np.float32)

    # Métrica interna: excluye la muestra de su prototipo. El adaptador ya la conoce.
    if num_classes > 1:
        adapted_logits = adapted_X @ C_txt_np.T
        proto_logits = adapted_X @ prototypes_np.T
        rows = np.arange(len(samples))
        loo = np.stack(class_sums)[y_np] - adapted_X
        loo /= np.maximum(np.linalg.norm(loo, axis=1, keepdims=True), 1e-8)
        own_class = np.sum(adapted_X * loo, axis=1)
        proto_logits[rows, y_np] = np.where(
            np.asarray(class_counts)[y_np] > 1, own_class, adapted_logits[rows, y_np]
        )
        combined_eval = 0.55 * adapted_logits + 0.45 * proto_logits
        trained_top1 = float((combined_eval.argmax(axis=1) == y_np).mean())
        top3_k = min(3, num_classes)
        top3_idx = np.argsort(-combined_eval, axis=1)[:, :top3_k]
        trained_top3 = float(np.mean([y_np[i] in top3_idx[i] for i in range(len(samples))]))
    else:
        trained_top1 = 1.0
        trained_top3 = 1.0

    prev_meta = load_model_meta()
    new_version = int(prev_meta.get("version", 0)) + 1
    heads, deciders = train_heads(
        [(s["sha256"], resolve_sample_image(s)) for s in samples],
        class_names,
        y_np,
        threads,
        TRAIN_DIR,
        new_version,
        report,
    )
    trained_at = _now()

    payload = {
        "catalog_version": CATALOG_VERSION,
        "version": new_version,
        "trained_at": trained_at,
        "resolution": resolution,
        "dim": int(X_np.shape[1]),
        "hidden": 256,
        "adapter_state": adapter.state_dict(),
        "class_names": class_names,
        "class_norm": [norm_label(c) for c in class_names],
        "class_counts": class_counts,
        "visual_prototypes": torch.from_numpy(prototypes_np),
        "text_prototypes": torch.from_numpy(C_txt_np),
    }

    metrics = {
        "base_top1": round(base_top1, 4),
        "trained_top1": round(trained_top1, 4),
        "trained_top3": round(trained_top3, 4),
        "initial_loss": round(initial_loss or 0.0, 4),
        "final_loss": round(final_loss, 4),
        "epochs": epochs,
    }
    meta = {
        "catalog_version": CATALOG_VERSION,
        "active": True,
        "version": new_version,
        "trained_at": trained_at,
        "num_samples": len(samples),
        "num_classes": num_classes,
        "deciders": deciders,
        "classes": [{"label": name, "count": cnt} for name, cnt in zip(class_names, class_counts)],
        "metrics": metrics,
        "resolution": resolution,
        "source": source,
    }

    history = load_history()
    history.append(
        {
            "version": new_version,
            "trained_at": trained_at,
            "num_samples": len(samples),
            "num_classes": num_classes,
            "metrics": metrics,
            "models": list(NAMES),
            "source": source,
        }
    )

    # Marcar muestras como entrenadas en esta versión
    with dataset_transaction():
        fresh = load_dataset()
        snapshots = {s["id"]: s for s in samples}
        for s in fresh["samples"]:
            snapshot = snapshots.get(s["id"])
            if snapshot and s["sha256"] == snapshot["sha256"] and _sample_text(s) == _sample_text(snapshot):
                s["trained_in_version"] = new_version
        # No publicar una versión incompleta si falla una escritura.
        files = [CHECKPOINT_FILE, DECISION_FILE, META_FILE, HISTORY_FILE, DATASET_FILE]
        with tempfile.TemporaryDirectory(dir=TRAIN_DIR) as backup:
            staging = Path(backup) / "new.pt"
            decision_staging = Path(backup) / "new.npz"
            torch.save(payload, staging)
            np.savez_compressed(decision_staging, **heads)
            staging.chmod(0o600)
            decision_staging.chmod(0o600)
            previous = {}
            missing = {path for path in files if not path.exists()}
            try:
                for path in files:
                    if path.exists():
                        old = Path(backup) / path.name
                        shutil.copyfile(path, old)
                        old.chmod(0o600)
                        previous[path] = old
                staging.replace(CHECKPOINT_FILE)
                decision_staging.replace(DECISION_FILE)
                _save_json(META_FILE, meta)
                _save_json(HISTORY_FILE, history[-50:])
                save_dataset(fresh)
            except Exception:
                for path in files:
                    if path in previous:
                        previous[path].replace(path)
                    elif path in missing:
                        path.unlink(missing_ok=True)
                raise

    if report:
        report(f"Los tres modelos están listos · {len(samples)} fotos")
    return meta


class TrainedModelOverlay:
    """Carga el adaptador entrenado y ajusta embeddings/puntuaciones durante la clasificación."""

    def __init__(self, checkpoint_path=CHECKPOINT_FILE):
        self.active = False
        self.version = 0
        self.adapter = None
        self.class_names = []
        self.class_norm = []
        self.visual_prototypes = None
        self.text_prototypes = None
        if not Path(checkpoint_path).is_file():
            return
        try:
            import torch
            from adaptador import ResidualAdapter

            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if ckpt.get("catalog_version") != CATALOG_VERSION:
                return
            adapter = ResidualAdapter(dim=ckpt.get("dim", 1024), hidden=ckpt.get("hidden", 256))
            adapter.load_state_dict(ckpt["adapter_state"])
            adapter.eval()
            self.adapter = adapter
            self.version = int(ckpt.get("version", 1))
            self.class_names = list(ckpt.get("class_names", []))
            self.class_norm = list(ckpt.get("class_norm", []))
            self.visual_prototypes = ckpt["visual_prototypes"].float().numpy()
            self.text_prototypes = ckpt["text_prototypes"].float().numpy()
            shape = (len(self.class_names), adapter.norm.normalized_shape[0])
            self.active = bool(
                bool(self.class_names)
                and len(self.class_norm) == len(self.class_names)
                and self.visual_prototypes.shape == self.text_prototypes.shape == shape
                and shape[1] == 1024
                and np.isfinite(self.visual_prototypes).all()
                and np.isfinite(self.text_prototypes).all()
            )
        except Exception as error:
            logging.warning(
                "No se pudo cargar el adaptador (%s). Se utilizará el modelo base.", type(error).__name__
            )
            self.active = False

    def adapt_vector(self, vector):
        if not self.active:
            return vector
        import torch

        v = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        with torch.inference_mode():
            out = self.adapter(torch.from_numpy(v).unsqueeze(0)).squeeze(0).numpy()
        return out

    def build_slot_alignment(self, slots, descriptions):
        """Mapea cada slot del documento a los prototipos entrenados (match exacto o similitud semántica)."""
        if not self.active or self.text_prototypes is None or len(self.class_names) == 0:
            return None
        desc_norm = descriptions / np.maximum(np.linalg.norm(descriptions, axis=1, keepdims=True), 1e-8)
        sim_slot_class = desc_norm @ self.text_prototypes.T  # (S, C)
        alignment = np.zeros_like(sim_slot_class, dtype=np.float32)
        for s_idx, slot in enumerate(slots):
            exact = norm_label(class_label(slot.title, slot.detail))
            exact_hits = [c_idx for c_idx, cn in enumerate(self.class_norm) if cn == exact]
            if exact_hits:
                for c_idx in exact_hits:
                    alignment[s_idx, c_idx] = 1.0
            else:
                best_c = int(np.argmax(sim_slot_class[s_idx]))
                best_sim = float(sim_slot_class[s_idx, best_c])
                rivals = np.delete(sim_slot_class[s_idx], best_c)
                margin = best_sim - float(rivals.max()) if rivals.size else 0
                if best_sim >= 0.72 and margin >= 0.05:
                    alignment[s_idx, best_c] = min(0.5, (best_sim - 0.65) / 0.35)
        row_sums = alignment.sum(axis=1, keepdims=True)
        strength = alignment.max(axis=1)
        alignment /= np.maximum(row_sums, 1e-8)
        return alignment, strength

    def boost_scores(
        self, raw_vector, base_scores, descriptions, slot_alignment_pack, weight=0.35, *, adapted=None
    ):
        if not self.active or weight <= 0:
            return base_scores
        if adapted is None:
            adapted = self.adapt_vector(raw_vector)
        adapted_text_scores = adapted @ descriptions.T
        blended = (1.0 - weight * 0.5) * base_scores + (weight * 0.5) * adapted_text_scores
        if slot_alignment_pack is not None:
            alignment, strength = slot_alignment_pack
            slot_proto = alignment @ (adapted @ self.visual_prototypes.T)
            proto_weight = weight * 0.5 * strength
            blended = (1.0 - proto_weight) * blended + proto_weight * slot_proto
        return blended


def test_classify_image(
    image_path, template_path=None, top_k=5, resolution=336, threads=6, trained_weight=0.35
):
    """Clasifica una sola imagen contra el catálogo (útil para verificación desde MCP o web)."""
    from perfil_documento import DocumentProfile

    tpl = Path(template_path) if template_path else None
    if tpl is not None:
        if not tpl.is_file():
            raise FileNotFoundError(f"No se encontró la plantilla: {tpl}")
        from docx import Document

        slots = collect_slots(Document(tpl))
    else:
        slots = _catalog_slots(get_catalog())
    if not slots:
        raise ValueError("No hay etiquetas aprendidas ni recuadros para clasificar.")
    profile = DocumentProfile(slots)

    def _tv(texts):
        mapping = encode_texts(texts, resolution=resolution, threads=threads)
        return np.stack([mapping[t] for t in texts])

    try:
        descriptions = profile.encode(_tv)
        src = Path(image_path)
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        vec = encode_images_cached([(digest, src)], resolution=resolution, threads=threads)[digest]
    finally:
        unload_mistral()

    base_raw = vec @ descriptions.T
    base_scores, cls_info = profile.classify(vec, base_raw)

    overlay = TrainedModelOverlay()
    if overlay.active and trained_weight > 0:
        align_pack = overlay.build_slot_alignment(slots, descriptions)
        adapted = overlay.adapt_vector(vec)
        final_raw = overlay.boost_scores(
            vec, base_raw, descriptions, align_pack, weight=trained_weight, adapted=adapted
        )
        final_scores, cls_info = profile.classify(adapted, final_raw)
    else:
        final_scores = base_scores

    decision_versions = {}
    if overlay.active and trained_weight > 0:
        from aprendizaje_decision import support

        for model in DECIDERS:
            values, version = support(model, [(digest, src)], slots, threads)
            if values is not None:
                final_scores = final_scores + 0.11 * values[0] * (1 - final_scores)
                decision_versions[model] = version

    order = np.argsort(-final_scores, kind="stable")
    results = []
    seen_classes = set()
    for idx in order:
        slot = slots[idx]
        # Some templates repeat the same ficha in multiple slots. Treat identical
        # zone/topic/title/detail combinations as one prediction for the tester.
        class_key = tuple(norm_label(value) for value in (slot.zone, slot.topic, slot.title, slot.detail))
        if class_key in seen_classes:
            continue
        seen_classes.add(class_key)
        results.append(
            {
                "rank": len(results) + 1,
                "slot_id": slot.number,
                "zone": slot.zone,
                "topic": slot.topic,
                "title": slot.title,
                "detail": slot.detail,
                "score": round(float(final_scores[idx]), 4),
                "base_score": round(float(base_scores[idx]), 4),
            }
        )
        if len(results) >= top_k:
            break
    return {
        "image": src.name,
        "trained_model_active": overlay.active,
        "trained_model_version": overlay.version,
        "decision_versions": decision_versions,
        "top_predictions": results,
        "hierarchy": cls_info,
    }


_CLI_PROGRESS_PREFIX = "__DOCUFORMA_PROGRESS__:"


def _write_cli_result(path, payload):
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Entrenamiento y prueba de Mistral, Decider XHigh y Decider Low."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train")
    train_p.add_argument("--resolution", type=int, default=336)
    train_p.add_argument("--epochs", type=int, default=80)
    train_p.add_argument("--threads", type=int, default=6)
    train_p.add_argument("--source", default="web")
    train_p.add_argument("--result-file", required=True)

    test_p = subparsers.add_parser("test")
    test_p.add_argument("--image", required=True)
    test_p.add_argument("--top-k", type=int, default=5)
    test_p.add_argument("--template", default=None)
    test_p.add_argument("--resolution", type=int, default=336)
    test_p.add_argument("--threads", type=int, default=6)
    test_p.add_argument("--trained-weight", type=float, default=0.35)
    test_p.add_argument("--result-file", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            payload = train_adapter(
                resolution=args.resolution,
                threads=args.threads,
                epochs=args.epochs,
                source=args.source,
                progress_cb=lambda msg: print(f"{_CLI_PROGRESS_PREFIX}{msg}", flush=True),
            )
        else:
            payload = test_classify_image(
                args.image,
                template_path=args.template,
                top_k=args.top_k,
                resolution=args.resolution,
                threads=args.threads,
                trained_weight=args.trained_weight,
            )
    except Exception as error:
        _write_cli_result(
            args.result_file,
            {"ok": False, "error_type": type(error).__name__, "error": str(error)},
        )
        return 1

    _write_cli_result(args.result_file, {"ok": True, "payload": payload})
    return 0


if __name__ == "__main__":
    sys.exit(main())
