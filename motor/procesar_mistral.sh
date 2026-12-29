#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$base/.." && pwd)"
export HF_HUB_OFFLINE=1
exec "$root/.venv/bin/python" "$base/procesar_mistral.py" "$@"
