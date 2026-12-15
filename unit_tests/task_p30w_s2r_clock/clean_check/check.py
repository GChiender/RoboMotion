"""Independent read-only check of same-layout clean braking trials. Requires only NumPy."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np

home=Path(__file__).resolve().parent
new=home.parent/'brake/clean'
orig=home.parents[1]/'task_p30w_s2r_initial/sites_verify/full'
def read(path):
    return list(csv.DictReader(path.read_text(encoding='utf-8-sig').splitlines()))

def stop25(q):
    good=(np.linalg.norm(q[:,7:9],axis=1)<=.01)&(abs(q[:,12])<=.05)
    return np.r_[np.zeros(24,bool),np.lib.stride_tricks.sliding_window_view(good,25).all(axis=1)]

def trial(path,sha,review,row,key):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    rp=path.with_name('review.json')
    assert hashlib.sha256(rp.read_bytes()).hexdigest()==review
    meta=json.loads(rp.read_bytes())
    start=meta['start']
    assert start==int(row['start']) and start%20==0
    i=start//20
    n=i+320
    rests=[e for e in meta['restarts'] if e[1]<n*20]
    assert len(rests)==int(row[key+'_attempts'])==1
    block,release,since=rests[0]
    assert release-start==int(row[key+'_resume']) and release%20==0
    j=release//20
    with np.load(path) as a:
        state=a['plant'][:n]
        warm=a['warm']
        q=np.vstack((warm[-1],state[:,:13]))
        T=a['torques'][i:i+60]
        ob=a['observations'][:n]
        cmd=a['command'][:n]
        mit=a['mit'][:n]
    assert len(state)==n and np.array_equal(ob[:,0],20*np.arange(n))
    stop=stop25(q)
    idx=np.flatnonzero(stop[i:j])
    onset=int(idx[0])*20 if len(idx) else -1
    lost=int(np.sum(stop[i:j-1]&~stop[i+1:j]))
    final=(int(np.flatnonzero(~stop[i:j])[-1])+1)*20
    assert not stop[i:i+61].any() and int(row[key+'_still'])==-1
    span=slice(j-100,j+1)
    truth=stop[span].all()
    sensor=(ob[span,6]==1).all()
    clear=(ob[span,10]==1).all() and (ob[span,11]==0).all()
    health=(ob[span,18]==0).all() and (ob[span,19]==1).all()
    guard=bool(truth and sensor and clear and health and (j-100-i)*20>=2200)
    assert guard and int(row[key+'_qualified'])==1
    assert np.all(ob[block//20:j,17]==0) and ob[j,17]==1
    active=(np.abs(cmd)>1.e-10).any(axis=1)
    switched=np.flatnonzero(active[:-1]&~active[1:])+1
    z=int(switched[0])
    assert z*20==int(row['changed']) and i<=z<j
    assert np.all(mit[z,-4:,4]==(8 if key=='new' else 12))
    assert np.all(mit[z+1:j,-4:,4]==12) and not active[z:j].any()
    x,y=(q[i:i+61,:2]-q[i,:2]).T
    scores=dict(peak=float(abs(T[:,0]).max()),over=int(T[:,2].sum()),
                shift=float(np.hypot(x,y).max()*1000),speed=float(np.hypot(*q[i,7:9])))
    for metric,val in scores.items():
        assert abs(val-float(row[key+'_'+metric]))<1.e-9
    return dict(**scores,stop=onset,final=final,lost=lost,resume=release-start,guard=int(guard),
                stop_from_zero=onset-(z-i)*20,zero=(z-i)*20), (warm,state[:z],ob[:z+1],cmd[:z+1],mit[:z],mit[z])

def compare(pair):
    row,src=pair
    assert row['source']==src['trace_sha']
    a,u=trial(Path(sys.argv[1])/src['trace'],row['source'],src['review_sha'],row,'old')
    b,v=trial(new/row['file']/'trace.npz',row['sha'],row['review'],row,'new')
    assert all(np.array_equal(i,j) for i,j in zip(u[:-1],v[:-1]))
    assert np.count_nonzero(u[-1]!=v[-1])==4
    return {'id':row['id'],'model':row['model'],**{'old_'+k:v for k,v in a.items()},**{'new_'+k:v for k,v in b.items()}}

def main():
    if not __debug__: raise RuntimeError('enable assertions')
    original={(r['id'],r['model']):r for r in read(orig/'逐圈.csv')}
    rows=read(new/'制动对照.csv')
    assert len(rows)==len(original)==120 and set(original)=={(r['id'],r['model']) for r in rows}
    with ThreadPoolExecutor(4) as pool:
        out=list(pool.map(compare,[(r,original[r['id'],r['model']]) for r in rows]))
    if '--csv' in sys.argv:
        w=csv.DictWriter(sys.stdout,fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
        return
    for group in ['all','sr9','fit1']:
        d=[r for r in out if group=='all' or r['model']==group]
        print(group,len(d))
        for k in ['stop','final','stop_from_zero','lost','peak','over','shift','resume','guard']:
            a,b=np.array([[r[p+'_'+k] for r in d] for p in ['old','new']])
            print(k,'min median max sum for old/new/diff',[(v.min().item(),float(np.median(v)),v.max().item(),v.sum().item()) for v in (a,b,b-a)],'lower equal higher',int(sum(b<a)),int(sum(b==a)),int(sum(b>a)))
            if k=='stop': print(Counter((b-a).tolist()))

if __name__=='__main__':main()
