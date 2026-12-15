"""Compute friction-limited bounds using stored per-contact force and moment arms."""
import sys,csv
from pathlib import Path
import numpy as np
from s2r_arrival.contact_bounds import score

def main(folder):
    rows=[];proof={}
    with (folder/'误差.csv').open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            k=r['case'];mode=r['mode']
            if mode not in ('prior','history'):continue
            with np.load(folder/(k+'.npz'))as z:
                data={'ti':z['truth1'],'0_measH':z['truth0'],'wire':z[mode+'_wire'],'0_loads':z[mode+'_loads']}
                for j in (4,12):
                    rec=list(score(data,k+'_'+mode,j,proof))
                    if abs(rec[2]['observed']-float(r['real'+str(j*5)]))>1.e-10:raise ValueError('observation')
                    if abs(rec[2]['sim']-float(r['sim'+str(j*5)]))>.003:raise ValueError('angular momentum')
                    print(k,mode,5*j,round(rec[2]['unexplained'],6))
                    rows.extend(dict(case=k,branch=mode,window_ms=j*5,**a)for a in rec)
    with (folder/'接触.csv').open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (folder/'证书.npz').open('xb')as f:np.savez_compressed(f,**proof)
if __name__=='__main__':main(Path(sys.argv[1]))
