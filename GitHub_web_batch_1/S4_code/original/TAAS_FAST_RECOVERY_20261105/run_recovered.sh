#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${1:?Pass the original experiment directory}"
shift
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
set +e
python -u "$HERE/run_recovered.py" --project "$PROJECT" "$@"
rc=$?
printf 'EXIT_CODE=%s\n' "$rc"
exit "$rc"
