#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$PATH"
is_env_existing=false
# If a valid project env already exists, reuse existing environment.
if [ -x .venv/bin/python ]; then
  if .venv/bin/python - <<'PY'
import sys
try:
    import pytest
except Exception:
    raise SystemExit(1)
if not ((3, 12) <= sys.version_info[:2] < (3, 14)):
    raise SystemExit(1)
PY
  then
    is_env_existing=true
    echo "Existing environment is valid; continue bootstrap."
  fi
fi

# Install Poetry if needed
if ! command -v poetry >/dev/null 2>&1; then
  curl -sSL https://install.python-poetry.org | python3 -
fi

if [[ "$is_env_existing" == false ]]; then
  # Use a real interpreter before recreating the venv
  PYTHON_BIN=""
  for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      candidate_path="$(command -v "$candidate")"
      if "$candidate_path" -c 'import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 14) else 1)'; then
        PYTHON_BIN="$candidate_path"
        break
      fi
    fi
  done
  echo "Environment missing or invalid; resetting it."
  if [ -z "$PYTHON_BIN" ]; then
    echo "No supported Python interpreter found. Need Python 3.12 or 3.13."
    exit 1
  fi
  echo "Creating new virtual environment."
  rm -rf .venv
  poetry env use "$PYTHON_BIN"
fi
poetry install --with dev
poetry run pre-commit install --install-hooks

echo "Bootstrap complete."
exit 0