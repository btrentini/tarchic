#!/usr/bin/env bash
set -euo pipefail

KERNEL_NAME="${KERNEL_NAME:-tarchic}"
DISPLAY_NAME="${DISPLAY_NAME:-tarchic}"

cd "$(dirname "$0")"
unset VIRTUAL_ENV

uv venv .venv --allow-existing --prompt "$KERNEL_NAME"
uv sync --group notebook
uv run --group notebook python -m ipykernel install \
  --user \
  --name "$KERNEL_NAME" \
  --display-name "$DISPLAY_NAME"

if [ "$#" -gt 0 ]; then
  uv run --group notebook python - "$KERNEL_NAME" "$@" <<'PY'
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

kernel_name = sys.argv[1]
for raw_path in sys.argv[2:]:
    path = Path(raw_path)
    with path.open("r", encoding="utf-8") as handle:
        notebook = nbformat.read(handle, as_version=4)
    NotebookClient(notebook, kernel_name=kernel_name, timeout=600).execute()
    with path.open("w", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    print(f"Executed {path} with kernel {kernel_name}")
PY
fi

echo "Installed uv environment: $(pwd)/.venv"
echo "Registered Jupyter kernel: $KERNEL_NAME"
echo "No browser was launched."
