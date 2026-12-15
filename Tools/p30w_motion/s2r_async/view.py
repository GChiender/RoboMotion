"""Rebuild the report from the checksummed derived measurements, with no network or images."""
import json,sys
from pathlib import Path
import numpy as np
from s2r_dispatch.collate import read,sha,require
from .catalog import MOTION,TREES


def write(root,path):
    folder=root/MOTION
    routes=read(folder/'核对-full/任务.csv')
    samples=read(folder/'物理子步.csv')
    for r in routes:
        group=[v for v in samples if v['trace']==r['trace']]
        require(len(group)==int(r['steps'])+1,'motion')
        r['peak']=max(float(v['peak_xyz']) for v in group)
    grades=read(folder/'静立/静立.csv')
    for r in grades:
        p=folder/'静立'/('{surface}_{model}_{mode}.npz'.format(**r))
        require(sha(p)==r['sha'],'trace')
        with np.load(p) as z:
            d=np.linalg.norm(z['motion'][:,:2]-z['position'][:2],axis=1)*1000
            r['d']=[0]+np.round(d[199::200],4).tolist()
            require(abs(max(d)-float(r['peak_mm']))<1e-6,'peak')
    data=dict(routes=routes,grades=grades,ground=read(root/TREES[2]/'任务.csv'),
              budgets=read(folder/'recorded/预算.csv'))
    html=Path(__file__).with_name('view.html').read_text()
    with path.open('x') as f:
        f.write(html.replace('__SOURCE__',json.dumps(data,ensure_ascii=False,allow_nan=False,
                      separators=(',',':')).replace('<','\\u003c')))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
