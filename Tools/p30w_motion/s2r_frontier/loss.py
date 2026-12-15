"""Read and independently score paired zero-speed disturbance rollouts."""
import hashlib,sys
from pathlib import Path
import numpy as np
from . import material,surface as s
from .surface import m,read,require,csv_out,slide

def measures(pose,v):
    require(len(pose)==len(v)+1 and np.isfinite(pose).all() and np.isfinite(v).all(),'samples')
    delta=np.linalg.norm(pose[1:,:2]-pose[0,:2],axis=1)*1000
    i=slide.settled(v[:,0],v[:,1],0)
    over=np.flatnonzero(delta>80)
    return dict(peak_mm=delta.max(),peak_ms=(1+int(delta.argmax()))*20,final_mm=delta[-1],
                over80_ms=(int(over[0])+1)*20 if len(over) else None,
                stable_ms=None if i is None else 20*i,peak_speed_mm_s=v[:,0].max()*1000,peak_spin=v[:,1].max())

def run(o,root,out):
    source=o/'视觉/停靠裕量01'
    rows=[];curves=[]
    old={r['site']:r for r in read(source/'共模核验/任务.csv') if r['model']=='sr9' and r['condition']=='normal'}
    for dirname,cases,arms,design in [('摩擦',s.CONDITIONS,s.METHODS,s.PLAN),('同长',material.CASES,material.ARMS,material.DESIGN)]:
        src=root/dirname
        cfg=m.load(src/'设计.json')
        require(cfg['sites']==list(s.SITES) and cfg['methods']==list(arms)
            and cfg['conditions']=={k:list(v) for k,v in cases.items()} and cfg['window']==220 and cfg['plan']==m.sha(design)
            and cfg['code']==m.sha(Path(s.__file__)) and cfg['clock']==m.sha(Path(s.age.__file__)) and
            cfg['archive']==m.sha(source/'SHA256SUMS'),'design')
        inputs=read(src/'注入.csv')
        require([r['site'] for r in inputs]==list(s.SITES),'site coverage')
        for r in inputs:
            site=r['site'];x=old[site];path=src/(site+'.npz')
            cut,start,end,first=[int(r[k]) for k in ['cut','start','end','first']]
            pos=cut-start
            require(m.sha(path)==r['file'] and m.sha(source/x['path'])==x['trace']==r['source'] and
                cut-first==10 and end-cut==220 and first*20==int(x['applied_ms']),'identity')
            with np.load(path) as z,np.load(root/'摩擦'/path.name) as a,np.load(source/x['path']) as tr:
                require(not tr['command'][start+1:cut].any() and tr['command'][start].any(),'stop')
                for kind in arms:
                    for key,(mu,duration,frozen) in cases.items():
                        prefix=kind+'_'+key+'_'
                        def field(name):
                            y=z[prefix+name]
                            require(len(y)==end-start and np.isfinite(y).all(),'invalid field')
                            require(np.array_equal(y[:pos],a[kind+'_dry_'+name][:pos]),'prior differs')
                            if key=='mu04':require(np.array_equal(y,a[kind+'_ice2_'+name]),'unmatched repeat')
                            return y
                        p,mit,v,sensor,fr,load=map(field,['pose','mit','peaks','reading','mu','load'])
                        if kind=='straight':
                            require(np.array_equal(tr['mit'][start:cut],mit[:pos]) and
                                    np.array_equal(tr['plant'][start:cut,:13],p[:pos]),'not the historical stop')
                        require(np.array_equal(p[0],tr['plant'][start,:13]) and np.array_equal(mit[0],tr['mit'][start]),'fork')
                        require(np.all(sensor[pos-1:,11]==1) and abs(mit[1:,-4:,2]).max()<=1.2,'cap')
                        # The trace stores post-step states and the corresponding pre-step sensed pose.
                        xy=np.round(p[:-1,:2],6)
                        if frozen:xy[pos-1:]=xy[pos-1]
                        require(np.allclose(xy,sensor[1:,:2],rtol=0,atol=1e-10),'observed pose')
                        if duration:
                            contact=fr[pos:pos+duration]
                            require((contact!=0).any() and np.all(contact[contact!=0]==mu),'contact')
                        require((load>=-1.e-8).all(),'normal force')
                        data=measures(p[pos-1:],v[pos:])
                        rows.append(dict(site=site,method=kind,scenario=key,mu=mu,duration_ms=duration*20,frozen=int(frozen),
                            applied_pre=int(abs(mit[pos-1,-4:,2]).max()>0),at_ms=cut*20,prior_mm=1000*np.linalg.norm(p[pos-1,:2]-p[0,:2]),
                            pre_speed_mm_s=1000*np.linalg.norm(p[pos-1,7:9]),pre_nm=abs(mit[pos-1,-4:,2]).max(),
                            active_ticks=int((abs(mit[pos:,-4:,2]).max(1)>0).sum()),**data,
                            max_from_stop_mm=1000*np.linalg.norm(p[:, :2]-p[0,:2],axis=1).max(),
                            travel_sha=hashlib.sha256(p.tobytes()).hexdigest(),source=r['source']))
                        for i in range(pos-1,len(p),5):
                            curves.append(dict(site=site,method=kind,scenario=key,ms=20*(i-pos+1),
                                drift_mm=1000*np.linalg.norm(p[i,:2]-p[pos-1,:2]),speed_mm_s=1000*v[i,0],
                                common_nm=mit[i,-1,2],contact_wheels=int((fr[i]>0).sum())))
    require(len(rows)==204 and len(curves)==204*45,'coverage')
    out.mkdir()
    csv_out(out/'滑移.csv',rows);csv_out(out/'过程.csv',curves)
    agg=[]
    for key in [*s.CONDITIONS,*material.CASES]:
        for kind in (s.METHODS if key in s.CONDITIONS else material.ARMS):
            x=[a for a in rows if a['scenario']==key and a['method']==kind]
            require(len(x)==6,'cross')
            peaks=[a['peak_mm'] for a in x]
            cells=[a['stable_ms'] for a in x if a['stable_ms'] is not None]
            agg.append(dict(scenario=key,method=kind,n=len(x),active_at_injection=sum(a['applied_pre'] for a in x),
                 median_mm=np.median(peaks),max_mm=max(peaks),min_mm=min(peaks),
                 excess=sum(int(a>80) for a in peaks),settled=len(cells),latest_ms=max(cells,default=None)))
    csv_out(out/'统计.csv',agg)
    for key in ('全部','受扰'):
        sub=[r for r in rows if key=='全部' or r['mu'] is not None]
        print(key,len(sub),len(set(r['travel_sha'] for r in sub)),sum(r['over80_ms']!=None for r in sub))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
