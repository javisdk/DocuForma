"""Lanza el servidor MCP STDIO con el Python activo."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-u", str(ROOT / "web" / "mcp_server.py"), *sys.argv[1:]])
