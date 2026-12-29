"""Carga Clipstral con pesos INT4 para inferencia en CPU."""

import gc
from pathlib import Path

import torch
from transformers import AutoModel


def cargar_mistral_4bit(model_path):
    """Carga pesos BF16 locales y cuantiza Linear a INT4 con activaciones INT8."""
    try:
        from torchao.quantization import (
            Int8DynamicActivationIntxWeightConfig,
            quantize_,
        )
        from torchao.quantization.granularity import PerGroup
    except ImportError as exc:
        raise RuntimeError("La ruta Mistral INT4 requiere torchao en el entorno virtual del proyecto.") from exc

    if not hasattr(torch, "int4"):
        raise RuntimeError("La versión instalada de PyTorch no ofrece soporte INT4.")

    model = AutoModel.from_pretrained(
        str(Path(model_path).resolve()),
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).eval()
    quantize_(
        model,
        Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4,
            weight_granularity=PerGroup(128),
        ),
    )
    gc.collect()
    return model.eval()
