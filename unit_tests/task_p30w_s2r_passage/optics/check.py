"""Evaluate the rendered mask with an independent segment vs. four sides oracle."""
import csv, hashlib, json, math, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_jointloop import sight
from s2r_passage import occlude
import numpy as np

HERE = Path(__file__).resolve().parent
LAYOUT = HERE.parents[1] / 'task_p30w_s2r_refuge/layout/正式/地图.json'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def free(rects, start, end):
    x,y=start
    a,b=end
    for l,d,r,u,_ in rects:
        if (l<=x<=r and d<=y<=u) or (l<=a<=r and d<=b<=u):
            return False
        if min(y,b)>u or max(y,b)<d or min(x,a)>r or max(x,a)<l:
            continue
        if a!=x:
            for xx in (l,r):
                t=(xx-x)/(a-x)
                if 0<=t<=1 and d<=y+(b-y)*t<=u:
                    return False
        if b!=y:
            for yy in (d,u):
                t=(yy-y)/(b-y)
                if 0<=t<=1 and l<=x+(a-x)*t<=r:
                    return False
    return True

def run(job):
    site,scene,x,angle,cam=job
    phi=math.radians(angle)
    pose=(x,4.,phi+cam*math.pi)
    look=(math.cos(phi),math.sin(phi))
    cam_origin=(x+.3*look[0],4.+.3*look[1])
    boxes=scene['boxes']
    bg=np.asarray(sight.image(pose,None,cam,False))
    f=48/math.tan(math.radians(59))
    examples={}
    row=dict(site=site,body_x=x,optical_deg=angle,camera=cam,frames=0,body_hidden=0,
             lens_hidden=0,red_columns=0,removed_columns=0,offscreen=0,unchanged=0,partial=0,
             hidden=0,raw_trigger=0,masked_trigger=0,below_threshold=0,
             red_despite_lens_hidden=0,trigger_despite_lens_hidden=0,
             lost_trigger=0,body_lens_disagree=0)
    images=hashlib.sha256()
    for idx in range(101):
        p=(2.6,2.+idx/25)
        key=(site,x,angle,cam,idx)
        body=free(boxes,pose[:2],p)
        lens=free(boxes,cam_origin,p)
        if occlude.visible(boxes,pose,p)!=body:
            raise ValueError(('range',key))
        raw=sight.image(pose,p,cam,False)
        actual=occlude.image(boxes,pose,p,cam,False)
        oracle=np.array(raw)
        active=np.flatnonzero(oracle[27,:,0]==214)
        removed=0
        z=sum((v-u)*h for v,u,h in zip(p,cam_origin,look))
        for col in active:
            offset=(47.5-int(col))/f
            ray=phi+math.atan(offset)
            length=z*math.hypot(1,offset)
            pixel=(cam_origin[0]+length*math.cos(ray),cam_origin[1]+length*math.sin(ray))
            if not free(boxes,cam_origin,pixel):
                oracle[:,col]=bg[:,col]
                removed+=1
        if oracle.tobytes()!=actual.tobytes():
            raise ValueError(('mask',key))
        images.update(actual.tobytes())
        area=int(np.count_nonzero(oracle[:,:,0]==214))
        if sight.interpret(actual)!=int(area>=9):
            raise ValueError(('detector',key))
        before=sight.interpret(raw)
        category=('offscreen' if len(active)==0 else 'unchanged' if removed==0 else
                  'hidden' if removed==len(active) else 'partial')
        if category not in examples and category!='offscreen':
            examples[category]=(key,np.stack((np.asarray(raw),oracle)))
        row['frames']+=1
        row['body_hidden']+=int(not body)
        row['lens_hidden']+=int(not lens)
        row['body_lens_disagree']+=int(lens!=body)
        row['red_columns']+=len(active)
        row['removed_columns']+=removed
        row[category]+=1
        row['raw_trigger']+=before
        row['masked_trigger']+=int(area>=9)
        row['below_threshold']+=int(0<area<9)
        row['red_despite_lens_hidden']+=int(not lens and area>0)
        row['trigger_despite_lens_hidden']+=int(not lens and area>=9)
        row['lost_trigger']+=int(before and area<9)
    row['rgb_sha256']=images.hexdigest()
    return row,examples

def verify(dest):
    assert digest(LAYOUT)=='977b8639293ce07e6d62000d4c8667e357c61ab1c843cb2c608dab203a85117a'
    assert digest(sight.__file__)=='2678185d1d26ddf86bcc17fc22b9b685da618b1a9b89ce91cecea79ea9c3c0bb'
    maps=json.loads(LAYOUT.read_text())
    jobs=[(s,maps[s],x,theta,j) for s in sorted(maps)
          for x in (1.21,1.51,1.81) for theta in (-25,0,25) for j in (0,1)]
    rows=[];examples={}
    with ProcessPoolExecutor(2) as pool:
        for row,frames in pool.map(run,jobs):
            rows.append(row)
            for category,item in frames.items():
                examples.setdefault(category,item)
    cols=list(rows[0])
    totals={k:sum(row[k] for row in rows) for k in cols[4:-1]}
    assert totals['frames']==58176==sum(totals[k] for k in ('partial','hidden','offscreen','unchanged'))
    assert totals['masked_trigger']+totals['lost_trigger']==totals['raw_trigger']
    assert {'hidden','partial','unchanged'}==set(examples)
    dest.mkdir(exist_ok=True)
    with (dest/'遮挡复验.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,cols)
        w.writeheader()
        w.writerows(rows)
    with (dest/'示例.npz').open('xb') as fp:
        np.savez_compressed(fp,**{k:v[1] for k,v in examples.items()})
    doc=dict(layouts=len(maps),groups=len(jobs),**totals,
             sites_with_lost_trigger=sorted({r['site'] for r in rows if r['lost_trigger']}),
             examples={k:v[0] for k,v in examples.items()},
             sha256={p.name:digest(p) for p in (LAYOUT,Path(sight.__file__),Path(occlude.__file__),Path(__file__),
                        HERE/'plan.md',dest/'遮挡复验.csv',dest/'示例.npz')})
    with (dest/'汇总.json').open('x') as fp:
        print(json.dumps(doc,ensure_ascii=False,indent=2),file=fp)
    print(totals)

if __name__=='__main__':
    verify(Path(sys.argv[1]))
