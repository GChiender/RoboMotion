"""Replay the hold branch independently on complete clipped zero command segments."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_margin import verify
from s2r_frontier.transfer_score import angles
from s2r_frontier import transfer as tx
from s2r_mission.branch import m,read,csv_out,require
from s2r_margin.verify import target as common


def angle_refs(heading_vector,h):
    x=np.asarray(heading_vector)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not np.isfinite(h):raise ValueError('heading')
    return np.angle(np.exp(1j*(x[0]-x))),np.angle(np.exp(1j*(h-x)))


def trigger(heading_vector,h,threshold=4.1,min_turn=3):
    d,e=angle_refs(heading_vector,h)
    ok=np.abs(e[0])<=np.deg2rad(3)
    out=(np.abs(d)>np.deg2rad(3.5))|((np.abs(d)>=np.deg2rad(min_turn))&(np.abs(e)>np.deg2rad(threshold)))
    return np.maximum.accumulate(ok&out&(d*e>0))


def reconstruct(wheel,ob,goal,h,k=32,dead=0,threshold=4.1,min_turn=3):
    data=ob.copy()
    data[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
    u=common('common',wheel,data,goal,h)
    t=trigger(ob[:,4],h,threshold,min_turn)
    if not np.any(t):return u
    d,e=angle_refs(ob[:,4],h)
    spin=k*np.sign(d)*np.where(d*e>0,np.minimum(abs(e),np.maximum(0,abs(d)-np.deg2rad(dead))),0)
    target=np.clip(u+spin[:,None]*np.array([-1,1,-1,1]),-1.2,1.2)
    for b in np.flatnonzero(t):
        u[b]=np.clip(target[b],u[b-1]-.12,u[b-1]+.12)
    return u

def readrefs(o):
    j=o/'视觉/接近串联01'
    refs={}
    for f in [j/'迁移核验/迁移.csv',j/'联合/接近对照.csv']:
        for r in read(f):
            if r['version']!='screen':continue
            path=j/r['source'] if 'source' in r else j/'policy'/r['path']
            require(m.sha(path)==r['trace'],'trace')
            refs[r['site'],r.get('model','sr9')]=path,r
    require(len(refs)==188,'reference inventory')
    return refs


def evaluate(o,root,maps,spec,refs):
    plan=m.load(root/'plan.json')
    require(plan['spec']==spec,'spec')
    for k,b,pairs,*timing in plan['trials']:
        th,min_turn=timing or (4.1,3)
        for site,dyn in pairs:
            r=root/(f'K{k}-{b}-{dyn}'+(f'-T{th}' if timing else ''))
            rec=m.load(r/(site+'.json'))
            require(rec['policy_log']==m.sha(r/(site+'.npz')) and rec['item']==m.load(r/f'sync100/late/{site}_{dyn}_normal.json'),'policy')
            def replay(mode,wheel,ob,goal,h):return reconstruct(wheel,ob,goal,h,k,b,th,min_turn)
            with patch.object(verify,'target',replay):
                row,steps,resets,photos,holds=verify.verify((o,r,'sync100',maps,spec['noise'],rec['item']))
            require(not row['invalid_steps'] and not row['invalid_restarts'] and not row['over_steps'],'acceptance')
            f=r/row['path']
            old,ref=refs[site,dyn]
            checks=angles(f.parent)
            with np.load(f) as z,np.load(old) as a:
                changed=np.flatnonzero((z['mit'][:min(len(a['mit']),len(z['mit']))]!=a['mit'][:min(len(a['mit']),len(z['mit']))]).any((1,2)))
                q=int(changed[0]) if len(changed) else len(z['plant'])
                require(np.array_equal(a['warm'],z['warm']),'warm')
                for key in ('requested','command','observations','mit','plant','torques'):
                    n=q+int(len(changed)>0 and key in ('observations','command','requested'))
                    require(np.array_equal(a[key][:n],z[key][:n]),'prefix '+key)
                if len(changed):
                    diff=z['mit'][q]-a['mit'][q]
                    require(not diff[:-4].any() and not diff[-4:,[0,1,3,4,5]].any() and abs(z['command'][q]).max()<=1.e-10,'first')
                else:require(ref['trace']==row['trace'],'unchanged')
            yield dict(group=root.name,site=site,dyn=dyn,k=k,dead=b,threshold=th,min_turn=min_turn,old=int(ref['strict']),
              first_ms=q*20 if len(changed) else None,angle_min=min(a[1] for a in checks),position_min_mm=min(a[2] for a in checks),
              path=str(f.relative_to(root)),reference=ref['trace'],**{key:row[key] for key in ('strict','steps','tasks','reason','signed','end_ms','trace','peak_nm','home_mm')})

if __name__=='__main__':
    o=Path(sys.argv[1]);maps,model,spec=tx.setup(o);refs=readrefs(o)
    for name in sys.argv[2:]:
        root=Path(name)
        rows=list(evaluate(o,root,maps,spec,refs))
        for r in rows:print(r['site'],r['k'],r['dead'],r['threshold'],r['first_ms'],r['reason'],round(r['angle_min'],3),round(r['position_min_mm'],2))
        csv_out(root.with_suffix('.csv'),rows)
