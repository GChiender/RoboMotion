"""One offline, self-contained comparison of independent MuJoCo trajectories."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_gapstudy.review import read,sha,require
from .clock import HERE
from .queue import PROFILES
def render(root):
    sites={}
    for tag,(table,folder,_,_) in PROFILES.items():
        visits=read(root/table/'到站.csv') if (root/table/'到站.csv').exists() else []
        for r in read(root/table/'执行.csv'):
            key=r['site']
            path=root/folder/'试验/pauseC/4/ok'/key
            f=path/r['source']
            require(sha(f)==r['trace'],'trajectory changed')
            design=json.loads((path/'单穿/设计.json').read_text())
            room=design['cases'][design['jobs'][0][0]]['cfg']['maps'][key]
            item=sites.setdefault(key,dict(geom={n:room[n] for n in ('size','boxes','points','start','label')},runs={}))
            require(item['geom']=={k:room[k] for k in item['geom']},'different site')
            with np.load(f) as z:
                xy=np.vstack([z['warm'][-1,:2],z['plant'][:,:2]])
                require((len(xy)-1)*20==int(r['end_ms']),'trace duration')
                path=np.vstack([xy[:-1:25],xy[-1]])
            stats=[int(v['ack']) for v in visits if v['site']==key]
            require(len(stats)==int(r['visits']),'receipts')
            item['runs'][tag]=dict(reason=r['reason'],route=np.round(path,3).tolist(),end=int(r['end_ms']),acks=stats,
               fault=int(r['fault_ms']) if r['fault_ms'] else None,qualified=int(r['qualified']),mode=r['mode'],
               pending=int(r['pending_capture']),home=round(float(r['home_mm']),2) if r['home_mm'] else None)
    require(len(sites)==32 and all(len(x['runs'])==2 for x in sites.values()),'coverage')
    slots=read(root/'调度/排班.csv')
    for item,span in zip(slots,read(root/'预算核对.csv'),strict=True):
        require(item['minutes']==span['minutes'] and item['jobs']==span['sites'],'wrong budget')
        item['span']=span
    rows=read(root/'处理/交接.csv')
    tests=read(root/'处理/长测.csv')
    signals={}
    for name,series in [('old','old'),('new','new')]:
        intervals=[r for r in rows if r['source']==series]
        info,=[r for r in tests if r['name']==series]
        require(len(slots)==300 and len(intervals)==8074 and sum(int(r['late']) for r in intervals)==int(info['late']),'late totals')
        signals[name]=[[round(int(r[k])/1e6,3) for k in ('rx_ns','latency_ns','wait_ns','service_ns','slack_ns')] +
                [int(r['measure_seq']),int(r['transfer_seq']),round(int(r['handoff'])/1e6,3),int(r['phases_late']),int(r['seq']),round(int(r['adjustment'])/1e6,3),round(int(r['lead'])/1e6,3)] for r in intervals]
    report=dict(late=int(tests[1]['late']),different=int(tests[1]['changes']),old=int(tests[0]['late']))
    curves={}
    source=HERE.parent if root==HERE else root
    for r in read(source/'slip/正式/转角.csv'):
        curves.setdefault(r['key'],{}).setdefault(r['mode'],[]).append([round(float(r[n]),5) for n in ('ms','measured','sim')])
    require(len(curves)==13 and all(len(k)==6 for k in curves.values()),'motion coverage')
    cases={}
    for name in ['ahead','stall','联合','60分']:
        item=json.loads((root/('调度/'+name+'.json')).read_text())
        cases[name]={k:item[k] for k in ('results','pending','unfinished','state')}
    content=json.dumps(dict(cases=cases,curves=curves,sites=sites,signals=signals,slots=slots,report=report),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return Path(__file__).with_suffix('.html').read_text().replace('%%DATA%%',content.replace('<','\\u003c'))
if __name__=='__main__':
    text=render(HERE)
    out=HERE/'先到计算.html'
    if sys.argv[1]=='build':
        with out.open('x') as f:f.write(text)
    elif sys.argv[1]=='verify':require(out.read_text()==text,'stale page')
    else:raise ValueError('invalid mode')
