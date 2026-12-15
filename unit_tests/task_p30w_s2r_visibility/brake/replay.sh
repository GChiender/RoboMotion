#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
out=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$out"
"$py" -Bu -m s2r_visibility.brake_sim "$o" "$main" "$old" "$out/dev" dev
for group in dev review; do
 "$py" -Bu -m s2r_visibility.brake_score "$o" "$main" "$old" "$out" "$group"
 "$py" -Bu -m s2r_visibility.brake_mix "$main" "$old" "$out" "$group"
 "$py" -Bu -m s2r_visibility.brake_filter "$o" "$main" "$old" "$out" "$group"
done
"$py" -Bu -m s2r_visibility.brake_summary "$out"
"$py" - "$out" "$t" <<'PY'
from pathlib import Path
import json,sys,hashlib
out,t=map(Path,sys.argv[1:])
ref=t/'正式'
for file in sorted(ref.rglob('*')):
    if not file.is_file() or file.name=='制动.md':continue
    p=out/file.relative_to(ref)
    if file.name=='冻结.json':
        # The first scoring CLI incorrectly requested its parent as output.
        # Only the output path differs between the sealed score source and current source.
        orig=(t/'score-before-path.txt').read_bytes()
        current=(Path('Tools/p30w_motion/s2r_visibility/brake_score.py')).read_bytes()
        assert current==orig.replace(b'sim.forward(o,main,old,out,stage)',b'sim.forward(o,main,old,out/stage,stage)')
        a,b=(json.loads(x.read_text()) for x in (file,p))
        assert a.pop('score')==hashlib.sha256(orig).hexdigest()
        assert b.pop('score')==hashlib.sha256(current).hexdigest()
        assert a==b
    else:assert file.read_bytes()==p.read_bytes(), p
print('MATCH')
PY
