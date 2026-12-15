"""Single-file viewer of 96 offline MuJoCo missions. No control or network dependencies."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

KINDS=('avoid_right','avoid_left','avoid_clear')
SITES=tuple('U'+str(i) for i in range(801,833))


def require(condition,label):
    if not condition:raise ValueError(label)


def runs(a):
    """Keep half-open runs, including the last 20 ms interval."""
    a=np.asarray(a)
    require(a.ndim==1 and len(a)>0 and np.isin(a,[0,1]).all(),'binary timeline')
    edges=np.flatnonzero(np.diff(np.r_[False,a.astype(bool),False]))
    return (edges.reshape(-1,2)*20).tolist()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def order(jobs):
    actual=[tuple(j[2:]) for j in jobs if j[:2]==['standard','medium']]
    expected=[(s,k,'lookout') for s in SITES for k in KINDS]
    require(sorted(actual)==sorted(expected),'96 distinct missions')
    return expected


def package(q):
    """Encode the observed poses at exact retained ticks, including the endpoint."""
    import base64
    require(q.ndim==2 and q.shape[1]==7 and len(q)>1 and np.isfinite(q).all(),'pose')
    a=np.arange(len(q))
    mask=(a<=1000)|(a%10==0)
    mask[-1]=True
    w,x,y,z=q[mask,3:7].T
    angles=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    values=np.rint(np.c_[q[mask,:2]*1000,np.degrees(angles)*100])
    require(np.abs(values).max()<32768,'pose bounds')
    return base64.b64encode(values.astype('<i2').tobytes()).decode('ascii'), len(values),float(np.degrees(angles[-1]))


def upstream(events,n):
    t=np.array([e['ms'] for e in events])
    require(len(t)>0 and t[0]==0 and (t%20==0).all() and (np.diff(t)>0).all(),'graph clock')
    ix=np.searchsorted(t,np.arange(n)*20,side='right')-1
    return np.array([e['upstream'] for e in events])[ix],np.array([e['permit'] for e in events])[ix]


def job(root,design,s,k):
    from s2r_crossing.metrics import assess
    cfg=design['cfg']
    folder=root/'standard/medium'/k/'lookout'
    p,=folder.rglob(s+'_sr9_flat_clean/review.json')
    f=p.with_name('trace.npz')
    h=p.parent.parent/'hold.npz'
    result=p.parent.parent/'result.json'
    link=folder/(s+'-link.json')
    source=read(folder/(s+'-run.json'))
    j=read(p)
    r=read(result)
    c=cfg['conditions'][k][s]
    checksum=sha(f)
    require(s==j['layout']==r['site']==source['site'] and source['kind']==k and source['arm']=='lookout'
            and r['map_sha']==cfg['maps'][s]['hash'] and r['end']==j['reason'],'identity')
    require(checksum==r['npz']==source['record']['trace'] and sha(folder/'mask/alert'/(s+'.json'))==source['record']['result']
            and sha(result)==read(next(folder.rglob(s+'_sr9_normal.json')))['entry']['row']['source']
            and sha(p)==r['decision'] and sha(h)==r['proof_sha'],'source digest')
    feed=read(link)
    with np.load(f) as trace,np.load(h) as hold:
        o=trace['observations']
        n=len(o)
        cmd=trace['command']
        q=np.vstack([trace['warm'][-1,:7],trace['plant'][:,:7]])
        a=hold['peak_xy'][160:]
        b=hold['peak_spin'][160:]
        require(len(a)==len(b)==len(cmd)==len(q)-1==n and r['ms']==n*20 and
              np.array_equal(o[:,0],np.arange(n)*20) and trace['columns'][17]=='permitted' and
              np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(cmd).all(),'trace clock')
    require(len(feed) in (n,n+1) and all(ms==i*20 and fault is None and type(ok)==bool
          for i,(ms,stamp,ok,fault,clear,allowed) in enumerate(feed)),'reception clock')
    warning=np.array([not e[2] for e in feed[:n]])
    high,permit=upstream(j['events'],n)
    enabled=o[:,17].astype(bool)
    require((enabled<=permit).all() and (permit<=high).all(),'permissions')
    stable=(a<=.01)&(b<=.05)
    rows=[runs(m) for m in (warning,high,enabled,cmd.any(axis=1),stable)]
    target=c['target']
    require(target==(k!='avoid_clear') and (target or not rows[0]),'target')
    start=c['start']+c['at'] if target else None
    poses,num,heading=package(q)
    mode='complete' if j['reason']=='complete' else 'review'
    require((mode=='complete')==(r['outcome']=='COMPLETED'),'verdict')
    distance=1000*np.linalg.norm(q[-1,:2]-cfg['maps'][s]['start'])
    rec=dict(job=['standard','medium',s,k,'lookout'],link=sha(link),record=source)
    audit=assess(root,design,rec)
    require(audit['end_ms']==n*20 and audit['trace']==checksum and
           audit['warning_ms']==(rows[0][0][0] if rows[0] else None),'score join')
    keep='panels passed entry_ms gap_mm strict500 body_fixed_ms upstream_fixed_ms graph_fixed_ms enabled_fixed_ms cmd_fixed_ms'.split()
    score={key:audit[key] for key in keep}
    return dict(kind=k,rows=rows,audit=score,reference=start,anchor=c['anchor'],offset=c['distance'],side=c['side'],
          end=n*20,num=num,poses=poses,reason=j['reason'],complete=mode=='complete',
          angle=round(heading,3),distance=round(float(distance),2),checks=[[x['station'],x['ms'],x['predicted']==x['expected']]
               for x in j['checks']],restarts=j['restarts'],trace=checksum,link=sha(link))


def collect(root):
    design=read(root/'设计.json')
    require(design['stage']=='full' and design['device'] is False,'offline experiment')
    cfg=design['cases']['standard']['cfg']
    sites={}
    for s,k,_ in order(design['jobs']):
        if s not in sites:
            m=cfg['maps'][s];route=cfg['closures'][s]
            require(m['size']==[16.4,11.2] and m['id']==s,'layout')
            sites[s]=dict(name=m['name'],boxes=m['boxes'],points=m['points'],start=m['start'],
                     cells=route['cells'],path=[m['start']]+[v for leg in route['legs'] for v in leg],cases=[])
        sites[s]['cases'].append(job(root,design["cases"]["standard"],s,k))
    return sites


def render(sites):
    data=json.dumps(sites,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return Path(__file__).with_suffix('.html').read_text(encoding='utf-8').replace('@@DATA@@',data)


if __name__=='__main__':
    data=collect(Path(sys.argv[1]))
    buf=render(data)
    with Path(sys.argv[2]).open('x',encoding='utf-8') as f:f.write(buf)
    print('Standard medium',len(data),sum(len(s['cases']) for s in data.values()),len(buf.encode('utf-8')))
