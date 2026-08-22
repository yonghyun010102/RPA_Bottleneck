#!/usr/bin/env bash
set -euo pipefail

RPA_PYTHON="${RPA_PYTHON:-python}"

"${RPA_PYTHON}" -m pytest -q
"${RPA_PYTHON}" -m rpa pilot "$@"
