"""Identidad visual conservadora para impedir copias repetidas en el documento."""

from dataclasses import dataclass
import hashlib

import numpy as np
from PIL import Image

from clasificar_fotos import read_photo


@dataclass
class Signature:
    ratio: float
    digest: str
    difference: int
    sample: np.ndarray


def fingerprint(path):
    image = read_photo(path)
    width, height = image.size
    hasher = hashlib.sha256(f"{width}x{height}:".encode())
    hasher.update(image.tobytes())
    digest = hasher.hexdigest()
    sample = np.asarray(image.resize((96, 96), Image.Resampling.LANCZOS), dtype=np.int16)
    gray = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    bits = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()
    return Signature(width / height, digest, int.from_bytes(bits, "big"), sample)


def same_photo(first, second):
    if first.digest == second.digest:
        return True
    if abs(first.ratio / second.ratio - 1) > 0.012:
        return False
    if (first.difference ^ second.difference).bit_count() > 19:
        return False
    delta = np.abs(first.sample - second.sample)
    if float(delta.mean()) > 2.8:
        return False
    # A change in one region is enough to keep two otherwise similar photos.
    blocks = delta.reshape(12, 8, 12, 8, 3).mean(axis=(1, 3, 4))
    return float(blocks.max()) <= 9.0


def visual_identities(paths):
    identities = {}
    representatives = []
    for name, path in paths.items():
        try:
            signature = fingerprint(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            identities[name] = name
            continue
        match = next((other for other, existing in representatives if same_photo(signature, existing)), None)
        identities[name] = match if match is not None else name
        if match is None:
            representatives.append((name, signature))
    return identities
