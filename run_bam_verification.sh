#!/usr/bin/env bash
set -euo pipefail
cd /scripts/clima/denis/cesm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
PYTHON=/scripts/subsaz/miniconda3/envs/subc/bin/python
log_dir=$("$PYTHON" -B -c 'from config import LOG_DIR; print(LOG_DIR)')
mkdir -p -- "$log_dir"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
exec > >(tee -a "$log_dir/bam_verification_${stamp}.log") 2>&1
trap 'status=$?; echo "Fim: $(date -u --iso-8601=seconds); status=$status"' EXIT
"$PYTHON" -u process_bam_verification.py "$@"
"$PYTHON" -u validate_verification_outputs.py --prefixes bam12_egeon --report-name bam12_egeon_verification_validation.json
