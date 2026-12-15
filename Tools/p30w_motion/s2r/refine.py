"""Fixed low-speed anchors from two earlier pulses. Retain the other two for transfer checks."""
from . import transform, history, DT, K
from .identify import old,score,write
from pathlib import Path
import sys,json,hashlib
import numpy as np

def run(out,prev):
    m=json.loads((out/'model.json').read_text())
    coef=np.r_[m['positive'],m['negative']]
    names=['原地左转60度_002','原地右转60度_001','原地左转60度_003','原地右转60度_002']
    anchors=[]
    for n,taps in zip(names[:2],[coef[:K],coef[K:]]):
        q=old(prev/'自动补录'/n/'data')
        u=q['command']
        if not np.allclose(abs(u[u!=0]),.18):raise ValueError('anchor speed')
        anchors.append(float(abs(np.median(q['angle'][-25:]))/(DT*np.count_nonzero(u)*sum(taps))))
    m.update(anchors=anchors,low_speed_development=names[:2],low_speed_recheck=names[2:],knots=[0,float(np.sqrt(.05)/1.3),.18,.54,1.])
    write(out/'model_v2.json',m)
    scores={}
    for n in names+['first','second']:
        q=np.load(out/(n+'.npz')) if n in ('first','second') else old(prev/'自动补录'/n/'data')
        est=history(transform(q['command'],anchors))@coef
        scores[n]=score(q,est,np.cumsum(est)*DT)
        print(n,round(scores[n]['yaw_rmse_deg'],3),round(scores[n]['gyro_z_rmse_rad_s'],4),round(scores[n]['final_error_deg'],2))
        np.savez_compressed(out/(n+'_v2.npz'),board=q['board'],observed=q['angle'],rate=q['rate'],command=q['command'],simulated=np.cumsum(est)*DT,estimate_rate=est)
    print(anchors)
    write(out/'transfer.json',scores)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
