"""Paired exposures on the previous world trajectory; downstream feedback is frozen."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv,sys,json
import numpy as np
from PIL import Image
from s2r_lighting import scene
from s2r_scenecam.rating import foreground
from s2r_scenecam.edge_eval import diagnose
from s2r_blind.observe import classify
from s2r_jointloop.sight import interpret
from s2r_station.run import bank,sha,require
from .edge import sample

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'unit_tests/task_p30w_s2r_wheelhold/main'
SRC=BASE/'回场'
PIN='3a2dbb1a4de5acfdc41713a3da01bd0fc3c28107e8a0e5ef6ece0fc184599ac9'
TIMES=(129300,129800,129900)

def roster():
    path=BASE/'对照/巡检.csv'
    require(sha(path)==PIN,'changed trial register')
    with path.open(encoding='utf-8-sig') as fh:
        rows=[r for r in csv.DictReader(fh) if r['arm']=='C05_v100']
    require([r['site'] for r in rows]==[f'K{i}' for i in range(601,633)],'roster')
    return rows

def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load(row):
    s=row['site']
    p=SRC/row['path']
    f=SRC/row['frames_path']
    journal=SRC/row['review_path']
    require(sha(p)==row['trace'] and sha(f)==row['rgb'] and sha(journal)==row['log'],'frozen source')
    doc=json.loads(journal.read_bytes())
    with np.load(p) as z:
        q=np.vstack([z['warm'][-2:,:7],z['plant'][:,:7]])
    with np.load(f) as z:
        rgb=z['rgb']
        clock=z['clock']
    count=int(row['exact_frames'])
    require(count==len(rgb)==len(clock)==2*((len(q)-2)//5+1),'pair count')
    i=np.arange(count)
    require(np.array_equal(clock[:,:2],np.column_stack((i//2*100,i%2))),'paired clock')
    return q,doc,rgb,clock

def vote(x):
    im=Image.fromarray(x)
    raw=interpret(im)
    return raw,classify(im,raw)

def sweep(row):
    s=row['site']
    q,doc,rgb,clock=load(row)
    spec=json.loads((SRC/row['arm']/s/'单穿/设计.json').read_bytes())
    b,name,k=spec['jobs'][0][:3]
    cfg=spec['cases'][b]['cfg']
    c=cfg['conditions'][k][s]
    layout=bank()['maps'][s]
    require(name==s and layout==cfg['maps'][s],'layout')
    a=scene.Room(layout)
    b=scene.Room(layout,1.5)
    hist=np.zeros((2,3,3),dtype=int)
    changed=[]
    records=[]
    h=sha256()
    first=[[None,None],[None,None]]
    for i,(t,cam,raw,code) in enumerate(clock.tolist()):
        q0=sample(q,t,cam)
        marker=foreground(c,None,t-4*cam,doc['start'])
        original=a.frame(q0,cam,marker)
        require(np.array_equal(original,rgb[i]) and vote(original)==(raw,code),'old exposure '+str((s,t,cam)))
        current=b.frame(q0,cam,marker)
        h.update(current.tobytes())
        new_raw,new_vote=vote(current)
        hist[cam,code,new_vote]+=1
        if code==1 and first[cam][0] is None:first[cam][0]=t
        if new_vote==1 and first[cam][1] is None:first[cam][1]=t
        if code!=new_vote or raw!=new_raw or code==2:
            x,y=diagnose(original),diagnose(current)
            changed.append(dict(site=s,t_ms=t,cam=cam,old=code,new=new_vote,raw=raw,new_raw=new_raw,
                   old_l=x['six_l'],old_r=x['six_r'],new_l=y['six_l'],new_r=y['six_r'],
                   old_full=x['full_r'],new_full=y['full_r'],marker=int(marker is not None),
                   source=sha256(original.tobytes()).hexdigest(),output=sha256(current.tobytes()).hexdigest()))
    for cam in range(2):
        records.append(dict(site=s,cam=cam,frames=int(hist[cam].sum()),old_first_ms=first[cam][0],new_first_ms=first[cam][1],
                    **{f'n{i}{j}':int(hist[cam,i,j]) for i in range(3) for j in range(3)},
                    trace=row['trace'],rgb=row['rgb'],paired_output=h.hexdigest()))
    print(s,len(rgb),len(changed),flush=True)
    return records,changed

def main(out,n):
    require(1<=n<=3,'cpu')
    out.mkdir()
    scene.compile_rays()
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(sweep,roster()))
    rec=[r for rows,_ in results for r in rows]
    ch=[r for _,rows in results for r in rows]
    require(sum(r['frames'] for r in rec)==270584 and [r['t_ms'] for r in ch if r['old']==2]==list(TIMES),'coverage')
    table(out/'照明.csv',rec)
    table(out/'变化.csv',ch)
    print('MATCH edge',len(rec),len(ch),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
