#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
PY=/home/zbf/miniconda3/envs/pi4_stream/bin/python
ROOT=/home/zbf/Desktop/codecode

echo "=== [1/4] Running row5_asymstream_tier1 on PointOdyssey test (13 sequences) ==="
"$PY" "$ROOT/scripts/run_eval.py" --config "$ROOT/configs/ablations/row5_asymstream_tier1.yaml" --dataset pointodyssey --split test

echo "=== [2/4] Running row2_naive_chunk on PointOdyssey test (13 sequences) ==="
"$PY" "$ROOT/scripts/run_eval.py" --config "$ROOT/configs/ablations/row2_naive_chunk.yaml" --dataset pointodyssey --split test

echo "=== [3/4] Running row3_masked_sim3 on PointOdyssey test (13 sequences) ==="
"$PY" "$ROOT/scripts/run_eval.py" --config "$ROOT/configs/ablations/row3_masked_sim3.yaml" --dataset pointodyssey --split test

echo "=== [4/4] Running row4_hybrid_window on PointOdyssey test (13 sequences) ==="
"$PY" "$ROOT/scripts/run_eval.py" --config "$ROOT/configs/ablations/row4_hybrid_window.yaml" --dataset pointodyssey --split test

echo "=== Rebuilding Combined PointOdyssey test Table ==="
"$PY" -c "
import json
from pathlib import Path
from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results

root = Path('$ROOT')
rows = []
for name in [
    'row0_full_joint',
    'row1_stride',
    'row2_naive_chunk',
    'row3_masked_sim3',
    'row4_hybrid_window',
    'row5_asymstream_tier1',
]:
    p = root / 'outputs/pointodyssey' / f'{name}_pointodyssey_test_results.json'
    if p.is_file():
        with p.open() as fh:
            rows.extend(json.load(fh)['summary'])
print(format_markdown_table(rows))
save_eval_results(root / 'outputs/ablation_suite', 'ablation_pointodyssey_test', rows, {'rows': rows})
"
echo "=== DONE PointOdyssey test suite ==="
