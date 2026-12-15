"""Create a portable explorer with metric plans, station receipts and downsampled trajectories."""
from pathlib import Path
import sys,json
import numpy as np
from s2r_dispatch.collate import read,load,sha,require
from .catalog import MOTION
from patrol30.mission import plan


def write(root,out):
    folder=root/MOTION
    sites=load(folder/'全部地图.json')
    items=read(folder/'全部环境.csv')
    for item in items:
        s=sites[item['site']]
        _,tasks=plan(s)
        item.update(home=s['start'],stops=s['points'],walls=s['boxes'],size=s['size'],
                    plan=[s['start']]+[v[1] for v in tasks if not v[3]])
    runs=[]
    for base in [folder,folder/'新图']:
        for r in read(base/'任务.csv'):
            f=base/r['surface']/r['rule']/'{site}_{model}_hybrid_{case}'.format(**r)
            meta=load(f/'result.json')
            trace=f/meta['name']/'trace.npz'
            require(sha(trace)==r['trace'] and meta['ms']==int(r['end_ms']),'proof')
            log=load(f/meta['name']/'review.json')
            r['receipts']=[[a['ms'],a['index']+1,log['tasks'][a['index']][3]] for a in log['replies'] if a['accepted']]
            with np.load(trace) as a:
                p=np.vstack((a['warm'][-1,:2],a['plant'][:,:2]))
                indexes=np.unique(np.r_[np.arange(0,len(p),10),len(p)-1])
                r['path']=np.c_[indexes*20,np.rint(p[indexes]*1000).astype(int)].tolist()
            runs.append(r)
    require(len(runs)==228 and len(items)==70,'truncated viewer')
    source=json.dumps(dict(sites=items,runs=runs),ensure_ascii=False,allow_nan=False,
                      separators=(',',':')).replace('<','\\u003c')
    html=Path(__file__).with_name('view.html').read_text()
    with out.open('x') as f:f.write(html.replace('__SOURCE__',source))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
