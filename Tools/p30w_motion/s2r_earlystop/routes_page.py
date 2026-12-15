"""Render offline route evidence directly from the published delta. No input or command channel."""
from pathlib import Path
import sys,json
from .grade import read,sha,load,require,np

def verdict(r):
    if r['passed']=='1':
        if r['reason']!='complete':raise ValueError('inconsistent')
        return '通过'
    return {'hold_timeout':'8 秒转复核','geometry_outside_arrival':'到位复核失败','complete':'观察窗内恢复'}[r['reason']]

def margin(r):
    return int(r['resume_ms'])-int(r['appearance_ms'])-3980 if r['resume_ms'] else None

def collect(root):
    data={}
    for cohort,key in [('新图','base'),('净空','more')]:
        f=root/'核验'/(cohort+'.csv')
        note=load(f.with_suffix('.json'))
        design=root/cohort/'设计.json'
        require(sha(f)==note['files'][f.name] and sha(design)==note['design'] and not note['device'],'score')
        cases=load(design)['cases']
        for r in read(f):
            if r['kind']=='avoid_clear' or r['mode']!='forecast':continue
            s=r['site']
            cfg=cases[r['batch']]['cfg']
            m=cfg['maps'][s]
            plan=[m['start']]+[p for leg in cfg['closures'][s]['legs'] for p in leg]
            meta={k:m[k] for k in ['name','family','size','boxes','points','start']}
            d=data.setdefault(s,dict(meta=meta,plan=plan,runs={}))
            require(d['meta']==meta and d['plan']==plan,'layout')
            p=root/r['source']
            require(sha(p)==r['trace'],'wrong trajectory')
            with np.load(p) as z:
                q=z['plant'][:,:2]
                track=np.round(q[::10],3).tolist()+[np.round(q[-1],3).tolist()]
            anchor=int(r['appearance_ms'])
            case=r['batch'].rsplit('_',1)[0]
            item=d['runs'].setdefault(case,{})
            require(key not in item,'duplicate')
            stop=int(r['resume_ms'] or r['review_ms'])
            item[key]=dict(track=track,reason=verdict(r),dt=margin(r),graph=int(r['graph_span_ms']),
                local=int(r['local_span_ms']),end=stop-anchor,start=int(r['graph_hold_ms'])-anchor,
                signed=int(r['signed']),steps=int(r['steps']),passed=int(r['passed']),sha=r['trace'],
                still=int(r['strict500']),overlap=float(r['body_overlap_ms']))
    require(len(data)==4 and all(len(d['runs'])==4 and all(set(z)=={'base','more'} for z in d['runs'].values()) for d in data.values()),'matrix')
    return data

def render(root):
    doc=Path(__file__).with_name('routes.html').read_text()
    return doc.replace('__DATA__',json.dumps(collect(root),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))

if __name__=='__main__':
    with Path(sys.argv[2]).open('x',encoding='utf-8') as out:out.write(render(Path(sys.argv[1])))
