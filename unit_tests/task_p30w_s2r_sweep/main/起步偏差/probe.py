from s2r_sweep import study,audit
import sys,numpy as np
from s2r_passage.study import load
root=study.HERE/'宽带'
cfg,model=study.design(True)
k=cfg['jobs'][0]
rec=load(root/k[1]/k[2]/(k[0]+'-run.json'))
try:audit.score((root,cfg,model,k,rec))
except Exception:
 tb=sys.exc_info()[2]
 while tb:
    if tb.tb_frame.f_code.co_name=='replay':
        x=tb.tb_frame.f_locals
        r=x['requested'];q=np.asarray(x['corrected'])
        ids=np.flatnonzero((r!=q).any(axis=1))
        print(len(ids),ids[:10],np.max(np.abs(r-q)))
        for a in ids[:5]:
            print('at',a,x['ob'][a,:6].tolist(),r[a].tolist(),q[a].tolist(),x['log'][a].tolist())
        print(x['review']['initial_xy'])
    tb=tb.tb_next
 raise
