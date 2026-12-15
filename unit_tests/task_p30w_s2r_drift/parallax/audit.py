"""Independent accounting on fixed outputs, including paired support and gap exclusions."""
import sys,csv,json
from pathlib import Path
import numpy as np
out=Path(sys.argv[1])
def table(n):
    with (out/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
lock=json.loads((out/'冻结.json').read_text())['limit']
for g in ('D1','D2'):
    t=table(g+'窗口');pairs=table(g+'双侧')
    for a in pairs:
        matched=[x for x in t if [x[k] for k in ('seq','turns','event','variant')]==[a[k] for k in ('seq','turns','event','variant')]]
        assert len(matched)==2
        for k in ('all','aux'):
            expected=-1 if any(not x['h50'] for x in matched)else int(all(float(x['h50'])>lock[x['camera']][k] for x in matched))
            assert int(a[k])==expected
    loops={x['seq']:x for x in pairs if x['variant']=='loop' and x['turns']=='1'}
    low=[x for x in t if x['variant']=='quiet']
    for c in ['video0','video2']:
        print(g,c,'peak',max(float(x['peak_rad_s']) for x in low if x['camera']==c),'missing and marked',sum(not x[c+'_h50']and int(x[c+'_marked'])>0 for x in pairs if x['variant']=='quiet'))
    local={x['seq']:x for x in pairs if x['variant']=='local' and x['turns']=='1'}
    common=[k for k in loops if min(int(loops[k]['aux']),int(local[k]['aux']))>=0]
    print(g,'paired available',len(common),'loop local',sum(int(loops[k]['aux'])for k in common),sum(int(local[k]['aux'])for k in common))
    for k in ['host_gap_ns','board_gap_ns']:
        cap=2e7 if k=='host_gap_ns'else 1e7
        valid=[r for r in t if r['variant']=='loop' and r['turns']=='1' and float(r[k])<=cap]
        opt=[x for x in loops if sum(r['seq']==x for r in valid)==2 and int(loops[x]['aux'])>=0]
        print(k,len(valid),'supported',len(opt),'aux',sum(int(loops[x]['aux'])for x in opt))
    print('trigger seq', [j for j,x in loops.items() if x['aux']=='1'])
    print('low high cases',[(x['seq'],x['video0_marked'],x['video2_marked'],x['video2_h50'])for x in pairs if x['variant']=='quiet' and float(x['video2_h50'] or '0')>4])
    print('board clock support max',max(int(a['board_gap_ns']) for a in t if a['variant']=='loop' and a['turns']=='1'))
print('OK')
