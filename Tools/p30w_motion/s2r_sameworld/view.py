"""Offline visual audit. Read simulated trajectories only, never copied live camera input."""
import csv,json,base64,sys
from pathlib import Path
import numpy as np
from .audit import one,load,sha,require,HERE

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def single(folder,row,allphotos,alljobs):
    site=row['site']
    def belongs(x):return (x['site'],x['arm'])==(site,row['arm'])
    m=load(one(folder,'地图.json'))[site]
    trace=folder.parent.parent/row['source']
    require(sha(trace)==row['trace'],'view source')
    with np.load(trace) as f:
        q=f['plant'];v=f['observations']
        raw=np.vstack([f['warm'][-1,:7],q[:,:7]])
        ix=np.unique(np.r_[np.arange(0,len(raw),10),len(q),*[int(row[k])//20 for k in ['fault_ms','move_ms','first_ms'] if row[k]]])
        track=np.column_stack([ix*20,np.rint(1000*raw[ix,:2]),np.rint(v[np.minimum(ix,len(q)-1),16])]).astype(int)
    report=load(trace.with_name('review.json'))
    photos=[p.copy() for p in allphotos if belongs(p)]
    for p in photos:
        image=trace.with_name('station1.png').parent/p['path']
        require(sha(image)==p['sha256'],'changed picture')
        p['url']='data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode('ascii')
    return dict(**row,layout=m,track=track.tolist(),stops=report['restarts'],
      points=[t[1] for t in report['tasks'] if t[-1]],photos=photos,jobs=[x for x in alljobs if belongs(x)])

def render(root):
    source=root/'评估'
    rows=read(source/'场景.csv')
    photos=read(source/'站点.csv')
    jobs=read(source/'工单.csv')
    records=[single(root/'连续'/r['arm']/r['site'],r,photos,jobs) for r in rows]
    data=json.dumps(records,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return Path(__file__).with_suffix('.html').read_text().replace('%%DATA%%',data)
if __name__=='__main__':
    with Path(sys.argv[2]).open('x',encoding='utf8') as f:f.write(render(Path(sys.argv[1])))
