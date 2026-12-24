#!/usr/bin/env bash
# Recreate the CPU-only environment. The sandbox excludes .venv from snapshots,
# so this must be re-run at the start of a session.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --no-cache-dir --upgrade pip
.venv/bin/pip install -q --no-cache-dir \
  torch --index-url https://pypi.org/simple
.venv/bin/pip install -q --no-cache-dir \
  numpy pyyaml matplotlib pandas reportlab tabulate pypdf pypdfium2 pillow tokenizers==0.21.1
.venv/bin/python -c "import torch, tokenizers; print('torch', torch.__version__, '| tokenizers', tokenizers.__version__)"
