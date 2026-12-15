"""Score a separate prediction branch and verify the reconstructed torque clock."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from s2r_passage import pipeline
from s2r_arrival import pulse
from . import audit,proof,anticipate
from .proof import read,require,save,sha,load,OLD,PLANS
import sys,numpy as np
ordinary=pulse.start

def trigger(headings,reference):
    first=ordinary(headings,reference)
    if len(headings)<=5 or abs(np.angle(np.exp(1j*(reference-headings[0]))))>np.deg2rad(3):return first
    turn=np.angle(np.exp(1j*(headings[0]-headings[5:])))
    error=np.angle(np.exp(1j*(reference-headings[5:])))
    velocity=np.angle(np.exp(1j*(headings[:-5]-headings[5:])))*10
    qualify=(turn*velocity>0)&(turn*error>0)&(abs(velocity)>.05)&(abs(turn)>=np.deg2rad(.5))
    hits=np.flatnonzero(qualify&(abs(turn)+.30*abs(velocity)>np.deg2rad(3.5)))
    if not len(hits):return first
    event=int(hits[0]+5)
    return event if first is None else min(event,first)


def verify(job):
    folder,row,ref,archive=job
    with patch.object(pulse,'start',trigger):
        base,_=proof.check(archive/ref['source'],False)
        result,events=audit.compare((folder,row,ref,archive,dict(base,trace=ref['trace'])))
    return result,events


def matched(base,root,nominal,out,n):
    out.mkdir()
    docs=[];ev=[]
    for kind in ('standard','buffer','new'):
        source=OLD if kind!='new' else base/'新图'
        reference=OLD/(PLANS[kind]+'核验') if kind!='new' else nominal/'straight'
        refs={(r['site'],r['kind']):r for r in read(reference/'任务.csv')}
        batch=read(root/kind/'任务.csv')
        cases=[(base/'提前'/kind,r,refs[r['site'],r['kind']],source) for r in batch]
        with ProcessPoolExecutor(n) as pool:results,events=zip(*pool.map(verify,cases))
        docs.extend(results);ev.extend(sum(events,[]))
        print(kind,len(batch),sum(x['triggers'] for x in results),flush=True)
    require(len(docs)==58 and not any(e['blocked'] for e in ev),'scope or alarm')
    save(out,'逐项',docs);save(out,'补偿',ev)


if __name__=='__main__':
    if sys.argv[1]=='pairs':matched(*map(Path,sys.argv[2:6]),int(sys.argv[6]))
    else:
        f=Path(sys.argv[1])
        if f.name=='new':
            selection=anticipate.configure('new')
            with patch.object(audit.novel,'configure',lambda arm:selection):
                audit.replay(f,Path(sys.argv[2]),int(sys.argv[3]))
        else:
            selection=anticipate.configure(f.name)
            with patch.object(audit.study,'schedule',lambda arm:selection):
                audit.replay(f,Path(sys.argv[2]),int(sys.argv[3]))
