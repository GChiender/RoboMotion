"""Respect both immutable seals. The first file glob predated the two additional tables."""
from release import lockfile
from s2r_handoff.optic_score import *
s,out,plan=map(Path,sys.argv[1:])
sealed=json.loads((out/'冻结.json').read_text())['proof']
current=frozen(out,plan)
additions=json.loads((out/'补充冻结.json').read_text())['proof']
need(additions==lockfile(out),'second seal')
diff=current['d1'].keys()-sealed['d1'].keys()
need(diff=={'D1交付分组.csv','D1交付复验.csv'},'additional table set')
for k in diff:need(current['d1'].pop(k)==additions[k],'new table')
need(current==sealed,'first seal')
print('verified original and supplemental tables')
compare(s,out,'D2')
need(json.loads((out/'D2概览.json').read_text())['packets'][0]>json.loads((out/'D1概览.json').read_text())['packets'][1],'overlap')
