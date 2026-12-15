"""Measure static projection residuals. No measured ground contacts assumed."""
from tempfile import TemporaryDirectory
import sys
import mujoco
from s2r_hipphase.plant_run import dump,put
from s2r_transfer.stand import _load
from .geometry_source import (HERE,PREVIOUS,Path,json,np,s,sha,capture,Geometry,SOURCE,
                             angle,unit,fit_rot,plane,need,edge,FILES)
from .geometry_math import pair,solve,infer,calf_shift
from .level import solve as zero_fit

PIN='03842611abd3b35fbb4e27990d8f256773a62369c2da1f72d8b601d47f71edbe'
CAL='左横移_003'
LEGS=('FL','RL','FR','RR')

def score(h):
    return dict(**dict(zip(LEGS,h)),span_mm=np.ptp(h),rms_mm=np.sqrt(np.mean(h*h)),
                diag_mm=(h[1]+h[2]-h[0]-h[3])/2)

def facts(items,g,ref):
    g0=Geometry(_load(SOURCE)[1]['sr8'].model)
    need(sha(PREVIOUS)==PIN,'reference')
    prior={m['clip']:m for m in json.loads(PREVIOUS.read_text())['clips']}
    poses=[]
    axes=[]
    for k,z in items.items():
        x=z['q']
        u=z['R'][2]
        c,a=g(x)
        n,_=plane(c,a)
        P,rx,ry=fit_rot(u,n)
        h=edge(c,a,u)*1000
        np.testing.assert_allclose(g(x+ref),g0(x),atol=1e-11,rtol=0)
        previous=None
        if k in prior:
            need(prior[k]['prefix_end']==z['hi'],'clock')
            previous=abs(h[[0,2,1,3]]-h.min()-prior[k]['static_mm']).max()
            need(previous<.2,'static geometry')
        z.update(c=c,a=a,n=n,u=u,P=P,h=h)
        yaw=np.degrees(np.arctan2(z['R'][1,0],z['R'][0,0]))
        poses.append(dict(sample=k,session=z['session'],kind=z['group'],start_ns=z['lo'],end_ns=z['hi'],
                          yaw_deg=yaw,rx_deg=rx,ry_deg=ry,**z['audit'],old_max_mm=previous,
                          **dict(zip(['ux','uy','uz','nx','ny','nz'],[*u,*n]))))
        for i,name in enumerate(s.NAMES):
            axes.append(dict(sample=k,joint=name,q_median=x[i],tau_mean=z['tau'][i],
                       **dict(zip('q_ref dq_ref ff_ref kp kd limit'.split(),z['mit'][i,:6]))))
    rows=[]
    y=items[CAL]
    offset=zero_fit(lambda v:edge(*g(calf_shift(y['q'],v)),y['u']),4)
    residual=zero_fit(lambda v:edge(*g(calf_shift(y['q'],v)),y['n']),4)
    for k,z in items.items():
        c,a,u=z['c'],z['a'],z['u']
        pred=dict(calf=edge(*g(calf_shift(z['q'],offset)),u)*1000,
            combined=edge(*g(calf_shift(z['q'],residual)),y['P']@u)*1000,
            sr8=edge(*g0(z['q']),u)*1000,sr9=z['h'],gravity=edge(c,a,z['acc'])*1000,
            fixed=edge(c,a,y['P']@u)*1000,height=z['h']-y['h'],free=edge(c,a,z['n'])*1000)
        for arm,h in pred.items():
            rows.append(dict(sample=k,session=z['session'],kind=z['group'],arm=arm,**score(h)))
    return poses,axes,rows,dict(calf=offset.tolist(),combined=residual.tolist())

def pairs(items):
    rows=[]
    for k,l in [*((t+'_pre',t+'_post') for t in FILES),('D_pre','D_mid'),('D_mid','D_post')]:
        z,v=items[k],items[l]
        n=pair(z['R'],v['R'],z['n'])
        b=z['P']@v['u']
        mat=v['R']@z['R'].T
        yaw=np.degrees(np.arctan2(mat[1,0],mat[0,0]))
        for mode,u in [('body',b),('world',n),('identity',v['u']),('free',v['n'])]:
            rows.append(dict(before=k,after=l,turn_deg_wrapped=yaw,mode=mode,
                         angle_deg=angle(u,v['n']),**score(edge(v['c'],v['a'],u)*1.e3)))
    return rows

def grouped(items):
    groups={k:('left' if k.startswith('CL') else 'right' if k.startswith('CR') else 'open')
        for k,z in items.items() if z['session']=='C' and z['group']!='presit'}
    rows=[]
    for test in ('left','right','open','future'):
        def excluded(k):return groups[k]!='open' if test=='future' else groups[k]==test
        obs=[(v['R'],(v['n']-v['u'])[:2]) for k,v in items.items() if k in groups and not excluded(k)]
        for mode in ('body','world','both'):
            par=solve(mode,obs)
            for k in groups:
                if not excluded(k):continue
                v=items[k]
                n=infer(v['R'],par)
                rows.append(dict(held=test,ntrain=len(obs),sample=k,mode=mode,
                                 **dict(zip(('bx','by','wx','wy'),par)),angle_deg=angle(n,v['n']),
                                 **score(edge(v['c'],v['a'],n)*1000)))
    return rows

def jacobian(g,z,axis):
    """Linearized height sensitivities per degree of tilt or reference, or per mm."""
    u=z['u']
    def delta(j):
        if j>=2:
            q=z['q'].copy()
            q[4*(j-2)+axis]-=h
            return edge(*g(q),u)
        return edge(z['c'],z['a'],unit(u+h*np.eye(3)[j]))
    cols=[]
    for j in range(6):
        h=1e-6
        b=delta(j)
        h=-h
        cols.append((delta(j)-b)/(2*h)*1000*np.pi/180)
    # Three independent zero-sum patterns for the four effective radii.
    wheel=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]).T*.5
    return np.c_[np.stack(cols,axis=1),wheel]

def identifiability(g,items):
    out=[]
    for case in ('anchor','C8','all'):
        keys=[k for k,z in items.items() if case=='all' or k==CAL or
              (case=='C8' and z['group']=='open')]
        design=np.vstack([jacobian(g,items[k],0) for k in keys])
        for k,subset in [('tilt_hip',list(range(6))),('tilt_height',[0,1,6,7,8]),
                         ('tilt_hip_height',list(range(9)))]:
            m=design[:,subset]
            sv=np.linalg.svd(m,compute_uv=False)/np.sqrt(len(m))
            sv=np.pad(sv,(0,len(subset)-len(sv)))
            out.append(dict(group=case,model=k,n=len(keys),columns=len(subset),
                 rank=int(np.linalg.matrix_rank(m,tol=1.e-7)),**{f's{i+1}':sv[i] if i<len(sv) else None for i in range(9)}))
        m=np.vstack([jacobian(g,items[k],2)[:,:6] for k in keys])
        sv=np.linalg.svd(m,compute_uv=False)/np.sqrt(len(m))
        sv=np.pad(sv,(0,6-len(sv)))
        out.append(dict(group=case,model='tilt_calf',n=len(keys),columns=6,
                    rank=int(np.linalg.matrix_rank(m,tol=1.e-7)),**{f's{i+1}':sv[i] if i<len(sv) else None for i in range(9)}))
    return out

def main(dest):
    need(dest.parent.resolve()==HERE and not dest.exists(),'output directory')
    g,ref,items,log,files,card=capture()
    poses,axes,rows,offsets=facts(items,g,ref)
    paired=pairs(items)
    held=grouped(items)
    limits=identifiability(g,items)
    with TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'data'
        p.mkdir()
        for title,data in zip(['选窗','姿态','关节','高差','转向','留组','可辨识性'],
                              [log,poses,axes,rows,paired,held,limits]):
            dump(p/(title+'.csv'),data)
        put(p/'来源.json',dict(device=s.DEVICE,urdf=s.SHA,names=s.NAMES,order=LEGS,files=files,
            previous=PIN,calf_rad=offsets,solver=sha(Path(__file__).with_name('level.py')),profiles=card['profiles'],numpy=np.__version__,mujoco=mujoco.__version__,
            code={f.name:sha(f) for f in [HERE/'plan.md',*sorted(Path(__file__).parent.glob('geometry*.py'))]}))
        p.rename(dest)
if __name__=='__main__':main(Path(sys.argv[1]))
