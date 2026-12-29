"""Cabezas supervisadas sobre la representación multimodal de cada Decider."""

import base64
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from catalogo_capturas import key
from clasificar_fotos import encode_photo

DECIDERS = {"decider-4b": "Decider XHigh", "decider-2b": "Decider Low"}
NAMES = {"mistral": "Mistral", **DECIDERS}
# Misma vista en entrenamiento e inferencia. Cambiar la firma invalida los vectores anteriores.
PROMPT = " Identify the main subject, visible details and context of this image. Subject:"
EDGE = 224


def signature(model):
    from decision_visual import MODELS

    spec = MODELS[model]
    digest = sha256(f"{model}:{EDGE}:{PROMPT}:last".encode())
    for name in ("gguf", "mmproj"):
        path = spec["dir"] / spec[name]
        size = path.stat().st_size
        digest.update(str(size).encode())
        with path.open("rb") as stream:
            for offset in (0, size // 2, max(0, size - 65536)):
                stream.seek(offset)
                digest.update(stream.read(65536))
    return digest.hexdigest()


def _unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, 1e-8)


def _cached(path, dim):
    try:
        vec = np.load(path, allow_pickle=False)
        if vec.shape == (dim,) and vec.dtype == np.float32 and 0.99 < np.linalg.norm(vec) < 1.01:
            return vec
    except (OSError, EOFError, ValueError, BadZipFile):
        pass
    return None


def vectors(model, fingerprint, items, threads, root, *, training=False, progress=None):
    """Un único servidor por pasada. Solo se persisten vectores de fotos de entrenamiento."""
    from decision_visual import MODELS, api, servidor

    cache = root / "vectores" / fingerprint
    if training:
        cache.mkdir(parents=True, exist_ok=True)
    dim = MODELS[model]["dim"]
    results = {}
    with ExitStack() as stack:
        url = None
        for n, (digest, path) in enumerate(items, 1):
            if n == 1 or n % 5 == 0 or n == len(items):
                if progress:
                    progress(n, len(items))
            if digest in results:
                continue
            target = cache / (sha256(str(digest).encode()).hexdigest() + ".npy")
            vec = _cached(target, dim)
            if vec is None:
                if url is None:
                    url = stack.enter_context(servidor(threads, modelo=model, embeddings=True))
                    marker = api(url + "/props")["media_marker"]
                photo = base64.b64encode(encode_photo(Path(path), EDGE)).decode("ascii")
                prompt = {"prompt_string": marker + PROMPT, "multimodal_data": [photo]}
                response = api(url + "/v1/embeddings", {"input": prompt})
                vec = np.asarray(response["data"][0]["embedding"], dtype=np.float32)
                if vec.shape != (dim,) or not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-8:
                    raise ValueError(f"{DECIDERS[model]} devolvió un vector visual inválido.")
                vec = _unit(vec)
                if training:
                    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                        np.save(tmp, vec, allow_pickle=False)
                    Path(tmp.name).replace(target)
            results[digest] = vec
    return np.stack([results[digest] for digest, _ in items])


def fit_head(features, targets, n_classes):
    """Regresión ridge multiclase. Resuelve en el espacio de menor dimensión."""
    center = features.mean(axis=0) if n_classes > 1 else np.zeros(features.shape[1], dtype=np.float32)
    x = _unit(features - center)
    y = np.eye(n_classes, dtype=np.float32)[targets]
    dual = x.shape[0] < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[:: len(gram) + 1] += 0.25
    weights = np.linalg.solve(gram, y if dual else x.T @ y)
    if dual:
        weights = x.T @ weights
    if not np.isfinite(weights).all():
        raise ValueError("No se pudo ajustar el clasificador de decisión.")
    return center, weights


def train_heads(items, labels, targets, threads, root, version, progress):
    heads = {"version": version, "labels": np.asarray(labels)}
    metadata = {}
    for step, (model, name) in enumerate(DECIDERS.items(), 2):

        def report(n, total):
            if progress:
                progress(f"{step} de 3 · {name} · Foto {n} de {total}")

        try:
            fingerprint = signature(model)
            features = vectors(model, fingerprint, items, threads, root, training=True, progress=report)
            center, weights = fit_head(features, targets, len(labels))
        except Exception as error:
            raise RuntimeError(f"No se pudo entrenar {name}. Comprueba sus archivos y llama-server.") from error
        heads[model + "_signature"] = fingerprint
        heads[model + "_center"] = center
        heads[model + "_weights"] = weights
        metadata[model] = {"dim": int(len(center)), "num_samples": len(items), "signature": fingerprint}
    return heads, metadata


def read_head(path, meta, model):
    if not meta.get("active") or model not in meta.get("deciders", {}):
        return None
    from decision_visual import MODELS

    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != meta["version"] or str(data[model + "_signature"]) != signature(model):
                return None
            labels = data["labels"].tolist()
            center, weights = data[model + "_center"], data[model + "_weights"]
            dim = MODELS[model]["dim"]
            if (
                not labels
                or labels != [entry["label"] for entry in meta["classes"]]
                or center.shape != (dim,)
                or weights.shape != (dim, len(labels))
                or not np.isfinite(center).all()
                or not np.isfinite(weights).all()
            ):
                return None
            return labels, center, weights
    except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile):
        return None


def support(model, items, slots, threads):
    """Alinea las columnas aprendidas con las fichas del documento, incluidas las repetidas."""
    from entrenar_mistral import DECISION_FILE, TRAIN_DIR, load_model_meta

    meta = load_model_meta()
    head = read_head(DECISION_FILE, meta, model)
    if head is None or not items:
        return None, None
    labels, center, weights = head
    columns = {key(label): i for i, label in enumerate(labels)}
    matches = [(j, columns[key(slot.label)]) for j, slot in enumerate(slots) if key(slot.label) in columns]
    if not matches:
        return None, None
    features = vectors(model, meta["deciders"][model]["signature"], items, threads, TRAIN_DIR)
    predictions = np.clip(_unit(features - center) @ weights, 0, 1)
    result = np.zeros((len(items), len(slots)), dtype=np.float32)
    for col, idx in matches:
        result[:, col] = predictions[:, idx]
    return result, meta["version"]


def apply_support(scores, model, items, slots, threads):
    learned, version = support(model, items, slots, threads)
    if learned is not None:
        # Refuerzo acotado antes del reparto. Un descarte previo sigue siendo un descarte.
        scores += np.where(scores > 0, 0.22 * learned * (1 - scores), 0)
    return version
