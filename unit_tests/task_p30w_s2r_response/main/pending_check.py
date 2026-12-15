"""Acceptance check of the historical lookup command. No dispatch is allowed."""
import subprocess,json
from pathlib import Path
r=Path(__file__).resolve().parents[3]/'Tools/p30w_motion/s2r_response/rerun.sh'
def run(*args):
    return subprocess.run([r,'pending',*args],capture_output=True,text=True,timeout=8)
for args in [('U801','pivot','6000'),('U832','home','200'),('U818','outbound','6000')]:
    p=run(*args)
    assert p.returncode==3,p
    row=json.loads(p.stdout)
    assert row['pending']==f'{args[0]}-{args[1]}:P30W:1:0:{row["cursor"]}' and row['status']=='REVIEW'
    assert not any(row[k] for k in ('device','permits','executions','new_receipts','resume'))
    print(row['pending'],row['status'])
for args in [(),('U833','home','200'),('U801','home','2'),("U801' OR 1=1","pivot","6000"),('U801','other','200')]:
    p=run(*args)
    assert p.returncode==2 and not p.stdout,p
print("PASS pending 3 queries, 5 invalid inputs")
