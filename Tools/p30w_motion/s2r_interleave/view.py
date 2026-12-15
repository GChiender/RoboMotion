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
    report=json.loads((root/'长测/结论.json').read_text())
    require(len(slots)==300 and report['count']==8074,'missing operation')
    intervals=read(root/'长测/交接.csv')
    require(len(intervals)==report['count'] and sum(int(r['late']) for r in intervals)==report['late'],'late totals')
    signals=[[round(int(r[k])/1e6,3) for k in ('rx_ns','latency_ns','wait_ns','service_ns','slack_ns')] + [int(r['measure_seq'])] for r in intervals]
    content=json.dumps(dict(sites=sites,signals=signals,slots=slots,report=report),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return Path(__file__).with_suffix('.html').read_text().replace('%%DATA%%',content.replace('<','\\u003c'))
if __name__=='__main__':
    text=render(HERE)
    out=HERE/'双摄交错.html'
    if sys.argv[1]=='build':
        with out.open('x') as f:f.write(text)
    elif sys.argv[1]=='verify':require(out.read_text()==text,'stale page')
    else:raise ValueError('invalid mode')
