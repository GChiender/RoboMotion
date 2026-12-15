"""Assemble a standalone dashboard from stored physics traces. No remote resources."""
from collections import defaultdict
import csv, json, sys
from pathlib import Path
import numpy as np
from .catalog import MOTION, require, relative, sha


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def payload(root):
    folder=root/MOTION
    maps=json.loads((folder/'闭环/地图.json').read_text())
    steps=defaultdict(list)
    for r in read(folder/'复核/到位.csv'):
        if r['model']=='sr9':
            steps[r['site'],r['method']].append([int(r['step']),int(r['decision_ms']),
                round(float(r['physical_error_deg']),3),int(r['inspect']),int(r['accepted'])])
    items=[]
    for r in read(folder/'对照/逐图.csv'):
        if r['model']!='sr9':continue
        site=r['site']
        scene=maps[site]
        require(scene['hash']==r['shape'] and len(scene['points'])==3,'layout')
        item=dict(site=site,label=r['layout'],kind=r['cohort'],size=scene['size'],boxes=scene['boxes'],
                  challenge=scene['challenge'],start=scene['start'],points=scene['points'],
                  delta=int(r['delta']),first=int(float(r['first_change_ms'] or '-1')),paired=int(r['paired']))
        for arm in ('base','policy'):
            f=root/relative(r[arm+'_path'])
            require(f.resolve().is_relative_to(root.resolve()) and sha(f)==r[arm+'_trace'],'trace')
            end=int(r[arm+'_end_ms'])
            with np.load(f,allow_pickle=False) as z:
                xy=np.vstack([z['warm'][-1,:2],z['plant'][:,:2]])
            require((len(xy)-1)*20==end and np.isfinite(xy).all(),'time')
            ids=np.unique(np.r_[np.arange(0,len(xy),10),len(xy)-1])
            item[arm]=dict(ok=int(r[arm+'_strict']),why=r[arm+'_reason'],end=end,
                           steps=int(r[arm+'_steps']),signed=int(r[arm+'_signed']),
                           data=steps[site,arm],path=np.rint(xy[ids]*1000).astype(int).tolist())
        items.append(item)
    require(len(items)==len({x['site'] for x in items})==100,'coverage')
    return sorted(items,key=lambda x:int(x['site'][1:]))


def write(root,out):
    data=json.dumps(payload(root),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with out.open('x',encoding='utf-8') as f:
        f.write(Path(__file__).with_name('viewer.html').read_text().replace('__DATA__',data))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
