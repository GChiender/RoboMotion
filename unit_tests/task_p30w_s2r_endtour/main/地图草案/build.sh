#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../.."
u=unit_tests/task_p30w_s2r_endtour
j="$u/main/地图草案"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
taskset -pc 0-3 $$ >/dev/null
case "$1" in
 test) /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$PWD/$j" --task gallery --phase "$2" -- "$p" -B -m unittest discover -s "$PWD/$j" -v ;;
 html) "$p" -B -c "from s2r_endtour.gallery import render;from pathlib import Path;Path('$j/环境地图册.html').write_text(render(Path('$u')),encoding='utf8')" ;;
 browser) node "$u/main/gallery.mjs" "$PWD/$j/环境地图册.html" "$PWD/$j/screens" ;;
esac
