"""Check stop commands after every route veto, including remaining wheel hold efforts."""
from pathlib import Path
import sys
import numpy as np
from s2r_mission.branch import m,read,require,csv_out

BATCHES=('全图','压力','按需','共模','时序延长')


def events(root):
    rows=[]
    for batch in BATCHES:
        for r in read(root/(batch+'核验')/'任务.csv'):
            if not r['review_ms']:continue
            j=int(r['review_ms'])//20
            f=root/r['path']
            require(m.sha(f)==r['trace'],'route')
            with np.load(f) as z:
                effort=z['mit'][j:,-4:,2]
                demand=z['requested'][j:]
                cmd=z['command'][j:]
                ob=z['observations'][j:]
                speed=np.linalg.norm(z['plant'][j:,7:9],axis=1)
                require(len(effort) and not demand.any() and not ob[:,17].any(),'released')
                # Keep the difference between a zero request and the rate-limited residual signal.
                require((np.diff(abs(cmd),axis=0)<=1.e-12).all() and not cmd[-1].any(),'not stopping')
                nz=abs(cmd).max(1)>1.e-10
                at=int(nz.sum())
                require(not nz[at:].any(),'new command')
                rows.append(dict(batch=batch,site=r['site'],method=r['arm'] if batch!='共模' else 'common',
                    model=r['model'],condition=r['condition'],reason=r['reason'],review_ms=int(r['review_ms']),
                    zero_request_ticks=len(cmd),residual_ms=at*20,end_mm_s=1000*speed[-1],peak_mm_s=1000*speed.max(),
                    hold_ms=int(np.sum(abs(effort[at:]).max(1)>1.e-12))*20,
                    max_hold_nm=abs(effort[at:]).max(),peak_mm=r['peak_mm'],first80_ms=r['first80_ms'],lag_ms=r['lag_ms']))
    return rows

if __name__=='__main__':
    rows=events(Path(sys.argv[1]))
    csv_out(Path(sys.argv[2]),rows)
    print(len(rows),'vetoes with',sum(r['hold_ms']>0 for r in rows),'residual efforts')
