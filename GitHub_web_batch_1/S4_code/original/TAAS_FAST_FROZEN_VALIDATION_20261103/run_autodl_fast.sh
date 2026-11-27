#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export TAAS_RELEASE_ROOT="$PWD/release"
export TAAS_JOINT_BACKEND=cuda TAAS_GPU_RHS_BATCH="${TAAS_GPU_RHS_BATCH:-1}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
set +e
python -u run_fast.py --input "$PWD/audit_review.zip" --output "$PWD/results_fast" "$@"
rc=$?
printf 'EXIT_CODE=%s\n' "$rc"
exit "$rc"
