#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_lighting/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "${2:-$t/../main}" "$tmp/page.html" "$t/正式/双摄光照.html" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys, json
from s2r_lighting import view
root, page, known = map(Path, sys.argv[1:])
html = view.render(root)
page.write_text(html, encoding='utf8')
source = (root/'看板.json').read_bytes()
db = json.loads(html.split('<script type="application/json" id="data">')[1].split('</script>')[0])
board = json.loads(source)
view.need(db['source'] == sha256(source).hexdigest(), 'source mismatch')
expected = {('W'+str(i), name) for i in range(101,133) for name in ('空场','单穿','后向')}
view.need({(r['site'],r['group']) for r in board['runs']}==expected, 'incomplete missions')
view.need(len(db['samples'])==len(board['samples'])==92, 'incomplete diagnostics')
for row in board['runs']:
    task = db['tasks'][row['site']][row['group']]
    for name in ('old', 'lit'):
        view.need(all(task[name][k]==v for k,v in row[name].items()), 'metrics mismatch')
for i, (orig, shown) in enumerate(zip(board['samples'], db['samples'], strict=True)):
    for k in ('group','site','id','slot_ms','stamp_ms','link','cam'):
        view.need(orig[k]==shown[k], 'wrong trial '+k)
    view.need(i in db['tasks'][orig['site']][orig['group']]['samples'], 'mislinked sample')
    for k in ('old','lit','cover'):
        view.need(orig[k]==db['images'][shown[k]['image']], 'changed image '+k)
        view.need(orig[k+'_vote']==shown[k]['code'], 'wrong vote '+k)
print('bound', db['source'], len(expected), 'mission pairs', 3*len(db['samples']), 'images')
digest=sha256(page.read_bytes()).hexdigest()
if known.exists():
    view.need(known.read_bytes()==page.read_bytes(), 'different page')
print('verified bytes', page.stat().st_size, digest)
PY
node "$t/check.cjs" "$tmp/page.html"
echo MATCH view
