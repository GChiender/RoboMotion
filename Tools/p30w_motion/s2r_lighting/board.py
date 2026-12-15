"""Compare matched exposures on the saved path, separately from independently integrated runs."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from s2r_earlystop.grade import read
from s2r_scenecam.board import png
from s2r_scenecam.edge_eval import diagnose
from s2r_scenecam import agent as old,world
from . import scene
from .run import PRIOR,sha,require,load,GROUPS
from .context import HERE

def same():
    samples=[]
    bank=load(PRIOR/'场景.json')['maps']
    paths={(g,r['site']):r for g in GROUPS for r in old.read(g)}
    for r in read(PRIOR.parent/'edge/正式/无效帧.csv'):
        g,s=r['group'],r['site']
        pose=paths[g,s]
        p=PRIOR/pose['source']
        require(sha(p)==pose['trace'],'trace')
        cam=int(r['cam']);t=int(r['slot_ms'])
        # The 92 errors are beyond all marker activity and beyond the first 20 s.
        require(t>45000 and t%100==0,'marker interval')
        with np.load(p) as z:
            u,v=z['plant'][t//20-2:t//20,:7]
        q=world.pose_at(u,v,cam)
        a=scene.Room(bank[s],0).frame(q,cam)
        require(hashlib.sha256(a.tobytes()).hexdigest()==r['pixels'],'old exposure')
        b=scene.Room(bank[s]).frame(q,cam)
        c=b.copy()
        x=0 if int(r['six_l'])>=10 else 84
        c[:,x:x+12]=12
        samples.append(dict(id=f'{g}-{s}-{cam}-{t}',group=g,site=s,cam=cam,slot_ms=t,stamp_ms=t-4*cam,link=r['link'],
            old=png(a),lit=png(b),cover=png(c),old_vote=diagnose(a)['vote'],lit_vote=diagnose(b)['vote'],
            cover_vote=diagnose(c)['vote']))
    require(len({r['id'] for r in samples})==len(samples)==92,'frames')
    return samples

def runs(pilot):
    rows=[]
    meta={(r['group'],r['site']):r for r in read(PRIOR.parent/'edge/正式/任务.csv')}
    for g in GROUPS:
        base=old.read(g)
        other={} if pilot else {v['site']:v for v in read(HERE/'核验'/(g+'.csv'))}
        def metrics(a):
            return dict(reason=a['reason'],**{k:int(a[k]) for k in 'complete qualified restarts unknown frames end_ms panels'.split()})
        for r in base:
            k=r['site']
            m=meta[g,k]
            prev=dict(**metrics(r),extra=int(m['linked']),wait_ms=int(m['linked_ms']),terminal=int(bool(m['terminal'])))
            if not pilot:
                new=other[k]
                out=dict(**metrics(new),**{key:int(new[key]) for key in ('extra','wait_ms','terminal')})
            rows.append(dict(group=g,site=k,old=prev,lit=prev if pilot else out))
    return rows

def make(pilot=False):
    return dict(samples=same(),runs=runs(pilot))
if __name__=='__main__':
    pilot='--preview' in sys.argv
    d=make(pilot)
    out=HERE/('pilot.json' if pilot else '看板.json')
    with out.open('x') as f:json.dump(d,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print(out.name,len(d['samples']),len(d['runs']),[(k,sum(s[k]==2 for s in d['samples'])) for k in ['old_vote','lit_vote','cover_vote']])
