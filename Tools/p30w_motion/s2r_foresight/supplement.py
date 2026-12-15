"""Check the steering bound in both records without changing the arrival criterion."""
import numpy as np
from .arrival_run import land,time_series
from .approach import EXTRA,G,SITES
from .run import MAIN,bank,load,require,sha
from .atlas import matched,csv_out,rows
from .run import rating

def compare(out):
    result=[]
    for s in SITES:
        tracks=[]
        for root in (MAIN,EXTRA):
            row,=(r for r in rating.read(root/'核验/单穿.csv') if r['site']==s)
            p=root/row['source']
            log=p.with_name('review.json')
            require(sha(p)==row['trace'] and sha(log)==row['log'],'evidence')
            doc=load(log)
            gate=land.GeometryGate(bank()['maps'][s])
            ob,req,cmd,depth,truth=time_series(p)
            ev=[]
            for d,x in zip(depth,doc['geometry'],strict=True):
                t=x['ms'];j=t//20-5
                f=gate.check(t,dict(stamp_ms=t-100,depth_mm=d,calibration=land.CALIBRATION),x['prior'],x['goal'])
                require(f==x['result'] and np.allclose(x['prior'],ob[j,2:5],rtol=0,atol=1e-12),'reconstruction')
                if x['goal'][:2]==[15.6,10.]:
                    ev.append(dict(time_ms=t,angle=f['error_deg']+f['yaw_pad_deg'],mm=1000*(f['error_m']+f['position_pad_m']),
                                   accepted=int(f['allow']),goal=x['goal']))
            require(len(ev)==2,'station')
            tracks.append((p,row,ev))
        (a,x,t),(b,y,u)=tracks
        require(np.allclose(t[-1]['goal'],u[-1]['goal'],rtol=0,atol=1e-12),'heading')
        with np.load(a) as v,np.load(b) as w:match=matched(v,w)
        require(match['difference']=='requested','first difference')
        result.append(dict(site=s,base_hash=x['trace'],extra_hash=y['trace'],shared_ms=20*match['count'],
            base_arrival_deg=t[0]['angle'],base_final_deg=t[1]['angle'],base_mm=t[1]['mm'],
            extra_arrival_deg=u[0]['angle'],extra_final_deg=u[1]['angle'],extra_mm=u[1]['mm'],
            base_ok=int(x['qualified']),extra_ok=int(y['qualified'])))
    csv_out(out/'进站.csv',result)
    for r in result:print(r['site'],r['shared_ms'],r['base_final_deg'],r['extra_final_deg'],r['extra_mm'],r['extra_ok'])
