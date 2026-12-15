"""Reconstruct all requested commands and slew limits through the old estimator verifier."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'task_p30w_s2r_transfer/pose'))
from verify_pose import check,unseen,write
root=Path(sys.argv[1])
scenes={s['id']:s for s in unseen()}
rows=[]
for e in json.loads((root/'runs.json').read_text()):
    k=e['layout']
    q=check(root/e['folder'],k,scenes[k])
    print(k,e['folder'],q['total'],q['changed'],flush=True)
    rows.append(dict(layout=k,folder=e['folder'],**q))
write(Path(sys.argv[2]),rows)
