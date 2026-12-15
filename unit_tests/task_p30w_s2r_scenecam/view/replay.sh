#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_scenecam/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "${2:-$t/../main}" "$tmp/page.html" "$t/正式/双摄场景.html" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys, json
from s2r_scenecam import view
root, page, known = map(Path, sys.argv[1:])
html = view.render(root)
page.write_text(html, encoding='utf8')
source = (root/'看板.json').read_bytes()
db = json.loads(html.split('<script type="application/json" id="data">')[1].split('</script>')[0])
board = json.loads(source)
view.need(db['source'] == sha256(source).hexdigest(), 'source mismatch')
expected = {('W'+str(i), name) for i in range(101,133) for name in ('空场','单穿','后向')}
view.need({(r['site'],r['test']) for r in board['runs']} == expected, 'incomplete group')
shots = 0
for r in board['runs']:
    episode = db['sites'][r['site']]['runs'][r['test']]
    for k in ('trace', 'reason', 'complete', 'change', 'path', 'alerts', 'pairs', 'steps', 'signed'):
        view.need(episode[k] == r[k], 'mission mismatch '+k)
    for shown, actual in zip(episode['frames'], r['frames'], strict=True):
        for k in ('t','ready','permit','cmd','speed','seen_t','seen_flags','flags'):
            view.need(shown[k] == actual[k], 'observation mismatch '+k)
        view.need(shown['pose'] == [actual[k] for k in ('x','y','yaw')], 'pose mismatch')
        view.need(shown['exposure'] == [shown['t'], shown['t']-4], 'camera times')
        for side, digest in zip(('front','rear'), shown['shots'], strict=True):
            view.need(db['images'][digest] == actual[side], 'image mismatch '+side)
            shots += 1
print('bound', db['source'], len(expected), 'missions', shots, 'shown images')
digest = sha256(page.read_bytes()).hexdigest()
if known.exists():
    view.need(page.read_bytes() == known.read_bytes(), 'frozen page mismatch')
print('verified bytes', page.stat().st_size, digest)
PY
node "$t/check.cjs" "$tmp/page.html"
echo MATCH view
