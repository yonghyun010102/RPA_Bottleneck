#!/usr/bin/env bash
set -euo pipefail

RPA_PYTHON="${RPA_PYTHON:-python}"

if [[ $# -lt 1 ]]; then
  echo "Usage: scripts/run_pipeline.sh coser|personagym [pipeline options]" >&2
  exit 2
fi

benchmark="$1"
shift
"${RPA_PYTHON}" -m rpa pipeline "${benchmark}" "$@"
