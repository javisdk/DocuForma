"""Instalador local. Las revisiones y huellas corresponden a Hugging Face."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

ENGINES = {
    "mistral-multimodal-embed-1b": {
        "repo": "mistralai/Mistral-Multimodal-Embed-1B",
        "revision": "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
        "hashes": {
            "config.json": "a4aad37f54a2574819c685cfbfb0b76b682e0ae1",
            "configuration_mistral_contrastive.py": "aec87591e3a474693e3ad0d190ea221ece1b744e",
            "image_processing_mistral_contrastive.py": "6b694324815d4fcde502bfdf9c8a0084619cc09a",
            "image_transforms.py": "cd5fed9db0fe98a90f3273e7f58efc54444046c9",
            "modeling_mistral_contrastive.py": "a53f80e31fd8fcbf5bc5b9b1d8a741250c4d3414",
            "processing_mistral_contrastive.py": "284dd177dccdf35ddfc23874f8aa78c7d71a5f25",
            "preprocessor_config.json": "ec1fd651c94a1e23b55a6db12b9b5dc59d3a6a6e",
            "processor_config.json": "e4bff96a51243a29bbc72b8aae002e67ba4c74f1",
            "special_tokens_map.json": "4ffe549691b9dc7eb0962c56f05cd4f6c793f1a8",
            "tokenizer_config.json": "e692faef98f6d7a1db3185b77f1f8becb46bc27d",
            "tokenizer.json": "4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471",
            "model.safetensors": "e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641",
        },
    },
    "decider-2b": {
        "repo": "mindchain/decider-2b-vision-GGUF",
        "revision": "8b93270a437ab78ec6853571650b30a7cc933f62",
        "hashes": {
            "decider-2b-vision.Q4_K_M.gguf": "eb5667fa86c45439c729da9d760c094b1af154573960559a2ecd92dde7797195",
            "mmproj-decider-2b-vision-f16.gguf": "4bbc8f570ad52331cd5594f252db37b5d473d507ef9a3d9b108c024e256dcc18",
        },
    },
    "decider-4b": {
        "repo": "Mapika/decider-4b-GGUF",
        "revision": "d3a78581751d518bbfa9e871a6d84059554d53c5",
        "sources": {
            "mmproj-BF16.gguf": ("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523")
        },
        "hashes": {
            "decider-4b-v3-Q4_K_M.gguf": "fc6e32a39ca74a4201f7a7b2393bde16b83b7c26957465f257ca75c5c3fc3b3a",
            "mmproj-BF16.gguf": "302b92d565080b9cc0281186979ae75a7429ec23d14f6f7607a035539b21f3a6",
        },
    },
}
for spec in ENGINES.values():
    spec["files"] = list(spec["hashes"])


def verified(file, expected):
    if not file.is_file() or file.is_symlink():
        return False
    with file.open("rb") as stream:
        if len(expected) == 40:  # Identificador de objeto Git para ficheros sin LFS
            digest = hashlib.sha1(f"blob {file.stat().st_size}\0".encode(), usedforsecurity=False)
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        else:
            digest = hashlib.file_digest(stream, "sha256")
    return digest.hexdigest() == expected


def validate_model(engine: str, root: Path) -> Path:
    for name, expected in ENGINES[engine]["hashes"].items():
        if not verified(root / name, expected):
            raise ValueError(f"Falta {name} o su contenido es incorrecto.")
    return root


def download(
    engine: str = "mistral-multimodal-embed-1b", root: Path | None = None, offline: bool = False
) -> Path:
    spec = ENGINES[engine]
    root = Path(root) if root else Path(__file__).resolve().parent / "modelos" / engine
    if offline:
        return validate_model(engine, root)
    root.mkdir(exist_ok=True, parents=True)
    for name, expected in spec["hashes"].items():
        dest = root / name
        if verified(dest, expected):
            continue
        repo, revision = spec.get("sources", {}).get(name, (spec["repo"], spec["revision"]))
        print(f"Descargando {repo}: {name}", flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with NamedTemporaryFile(dir=root, delete=False) as out:
            tmp = Path(out.name)
        try:
            with requests.get(url, timeout=(15, 120), stream=True) as response, tmp.open("wb") as out:
                response.raise_for_status()
                for block in response.iter_content(1024**2):
                    out.write(block)
            if not verified(tmp, expected):
                raise ValueError(f"Contenido incorrecto: {name}")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motor", choices=["todos", *ENGINES], default="todos", nargs="?")
    parser.add_argument("--offline", action="store_true", help="Verificar sin utilizar la red")
    args = parser.parse_args()
    for engine in ENGINES if args.motor == "todos" else [args.motor]:
        try:
            download(engine, offline=args.offline)
        except (ValueError, OSError) as exc:
            parser.exit(
                1,
                f"No se pudo instalar {engine}: {type(exc).__name__}. Revisa la conexión y el espacio disponible.\n",
            )
        print(f"{engine} verificado.")


if __name__ == "__main__":
    main()
