#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "Launching NeuroAtlas 3D Connectome Explorer at http://127.0.0.1:8765/ ..."
if command -v python3 >/dev/null 2>&1; then
    exec python3 BrainAtlasViewer/serve.py --port 8765
else
    exec python BrainAtlasViewer/serve.py --port 8765
fi
