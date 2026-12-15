"""Regenerate both original folds/read-only, preserving tables and lock byte for byte."""
import s2r_drift.parallax_run as raw
import s2r_drift.parallax_score as score
import csv,io
from probe import *

s,out,dt=map(Path,sys.argv[1:])
lock=json.loads((out/'冻结.json').read_text())
need(lock['files']==checkfiles(out,dt),'lock')
def verify(path,rows):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader();w.writerows(rows)
    need(f.getvalue().encode('utf-8-sig')==path.read_bytes(),path.name)
    print('identical',path.name,len(rows),flush=True)
raw.write=score.write=verify
for g in ['D1','D2']:
    Trial(s,out,g).run()
    rows=decorate(out,g)
    if g=='D1':need(calibrate(rows)==lock['limit'],'thresholds')
    score.report(out,g,rows,lock['limit'])
print('both folds replayed')
