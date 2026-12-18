#!/usr/bin/env bash
set -euo pipefail
cd /scripts/clima/denis/cesm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/matplotlib-regions
PYTHON=/scripts/subsaz/miniconda3/envs/subc/bin/python
"$PYTHON" -u process_aroc_verification.py
"$PYTHON" - <<'PY'
import json
from config import AROC_DIR, REGION_BOXES_DIR
root = REGION_BOXES_DIR
boxes=json.loads((root/'region_boxes.json').read_text())
boxes.update(json.loads((root/'region_boxes_norte_do_nordeste.json').read_text()))
out = AROC_DIR / 'figures/verification/regions'
out.mkdir(parents=True,exist_ok=True)
(out/'arocmed_region_boxes.json').write_text(json.dumps(boxes,ensure_ascii=False,indent=2)+'\n')
PY
aroc_dir=$("$PYTHON" -B -c 'from config import AROC_DIR; print(AROC_DIR)')
regions_dir="$aroc_dir/figures/verification/regions"
"$PYTHON" plot_regional_correlation_bars.py --metric arocmed --input-dir "$aroc_dir" --boxes "$regions_dir/arocmed_region_boxes.json" --output-dir "$regions_dir/bars"
"$PYTHON" validate_aroc_outputs.py
