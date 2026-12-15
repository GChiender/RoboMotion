"""Select archived trajectories with any activations. No closed-loop results inferred for them."""
from pathlib import Path
from s2r_arrival.drift_score import readrefs,trigger,m,require,csv_out,np
import sys

def screen(refs,threshold,min_turn):
    for (site,dyn),(f,r) in refs.items():
        with np.load(f) as z:ob=z['observations'];cmd=z['command']
        with np.load(f.parent.parent/'monitor.npz') as a:cap=a['anchors'][80:,1].astype(bool)
        with np.load(f.parent.parent/'hold.npz') as a:q=a['clock'][160:,1:5]
        zero=np.max(abs(cmd),axis=1)<=1.e-10
        j=np.arange(len(cmd))
        compare=np.maximum.accumulate(np.where(zero&(abs(q).max(1)>=12.49),j,-1))>np.maximum.accumulate(np.where(~zero,j,-1))
        require(np.array_equal(cap,compare),'cap')
        task=m.load(f.with_name('review.json'))['tasks']
        active=[];n=0
        for i,k in np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2):
            h=task[int(ob[i,1])][2]
            mask=trigger(ob[i:k,4],h,threshold,min_turn)
            n+=1
            if mask.any():active.append(int((i+np.argmax(mask))*20))
        yield dict(site=site,dyn=dyn,threshold=threshold,min_turn=min_turn,stops=n,changed=len(active),first_ms=min(active,default=None),trace=r['trace'],strict=int(r['strict']))

if __name__=='__main__':
    refs=readrefs(Path(sys.argv[1]))
    rows=[]
    for th,n in ((4.1,3),(3.5,2),(3.,2)):
        a=list(screen(refs,th,n));rows.extend(a)
        print(th,n,sum(r['changed'] for r in a),sum(r['changed']>0 for r in a),[r['site'] for r in a if r['changed'] and not r['strict']],flush=True)
    csv_out(Path(sys.argv[2]),rows)
