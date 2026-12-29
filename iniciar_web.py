"""Lanza la aplicación con el Python del entorno activo, en Windows o Linux."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(ROOT / "web" / "app.py"), *sys.argv[1:]])
