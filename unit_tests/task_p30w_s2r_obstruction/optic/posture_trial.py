"""Read-only counterfactual projection from the main panel's simulated 7-element qpos."""
import json
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from s2r_obstruction.optic import read_rgb, render
from s2r_obstruction.optic_camera import DX,DY,DZ,GAIN,HEIGHT,OFFSET,STANDOFF
from s2r_obstruction.optic_gate import StationGate
from s2r_obstruction.optic_run import panel,_write

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent/'main/实跑'


def origin_rays(pose):
    if len(pose)!=7 or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>1e-6:
        raise ValueError('qpos')
    w,x,y,z = pose[3:]
    rot = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                    [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                    [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
    center = np.asarray(pose[:3])+rot@[OFFSET,0,.12]
    rays = np.einsum('ij,jkl->ikl',rot,np.array([DX,DY,DZ]))
    return center,rays


def full(scene,leg,pose,signal):
    origin,rays = origin_rays(pose)
    start = origin[:,None,None]
    inv = 1/np.where(abs(rays)>1e-10,rays,1e-10)
    wall = np.array([*scene['size'],3.6])[:,None,None]
    hit = (np.where(rays>0,wall,0.)-start)*inv
    depth = hit.min(axis=0)
    obj = np.where(hit[2]<=depth,np.where(rays[2]>0,2,1),0)
    for i,(a,b,c,d,h) in enumerate(scene['boxes']):
        lo = (np.array([a,b,0.])[:,None,None]-start)*inv
        hi = (np.array([c,d,h])[:,None,None]-start)*inv
        enter = np.minimum(lo,hi).max(axis=0)
        leave = np.maximum(lo,hi).min(axis=0)
        closer = (enter<=leave)&(enter<depth)&(enter>0)
        depth[closer] = enter[closer]
        obj[closer] = 3+i%3
    rgb = np.array([(174,194,210),(83,107,130),(221,229,236),
                    (78,118,147),(144,131,116),(77,141,129)])[obj]
    x,y,z = start+rays*depth
    rgb[((x+y)%1<.032)|(z%.7<.013)] = (65,80,96)
    approach,target = np.array(leg[-2:],dtype=float)
    n = np.r_[target-approach,0.]
    n /= np.linalg.norm(n)
    center = np.r_[target,HEIGHT]+n*STANDOFF
    normal = n[0]*rays[0]+n[1]*rays[1]
    normal = np.where(abs(normal)<1e-10,1e-10,normal)

    def face(offset,width,half):
        distance = ((center-origin)@n-offset)/normal
        x,y,z = start+rays*distance-center[:,None,None]
        across = n[1]*x-n[0]*y
        keep = (distance>0)&(distance<depth)&(abs(across)<width)&(abs(z)<half)
        return keep,across,abs(z)

    board,u,v = face(0,.3,.094)
    rgb[board] = (33,38,41)
    for col in (-.2,0.,.2):
        i = abs(u-col)
        square = board&(i<.08)&(v<.08)
        if signal=='open':
            rgb[square] = (16,211,46)
            rgb[square&(i<.017)&(v<.055)] = (245,245,245)
        elif signal in ('closed','occluded'):
            rgb[square] = (225,28,25)
            rgb[square&(i<.055)&(v<.017)] = (245,245,245)
        else:
            raise ValueError('signal')
    if signal=='occluded':
        rgb[face(.03,.35,.14)[0]] = (65,79,86)
    return np.rint(rgb*GAIN[:,:,None]).astype(np.uint8)


def digest(data):
    return sha256(data).hexdigest()


def inputs(samples=SAMPLES):
    rows,excluded = [],[]
    for arm in ('baseline','policy'):
        for m,s,leg in panel():
            site = m['site']
            path = samples/arm/(site+'_normal')
            logfile = path/'log.json'
            if not logfile.exists():
                excluded.append(dict(arm=arm,site=site,reason='no_log_at_freeze'))
                continue
            log = json.loads(logfile.read_bytes())
            if not log['sign']:
                excluded.append(dict(arm=arm,site=site,reason=log['outcome']))
                continue
            sign = log['sign']
            if sign['signal']!='open' or len(sign['samples'])!=3:
                raise ValueError('unexpected baseline')
            with np.load(path/'trace.npz',allow_pickle=False) as folder:
                state = folder['state']
            with np.load(path/'sign.npz',allow_pickle=False) as folder:
                rgb = folder['rgb']
            for k,item in enumerate(sign['samples']):
                clock = item['ms']
                if clock!=sign['ms']+k*100 or clock%20:
                    raise ValueError('clock')
                q = state[(clock+3200)//20]
                if not np.array_equal(q[[0,1,-1]],item['pose']):
                    raise ValueError('pose mismatch')
                original = render(s,leg,item['pose'],'open')
                if digest(rgb[k].tobytes())!=item['sha256'] or not np.array_equal(rgb[k],original):
                    raise ValueError('pixel mismatch')
                xyz,_ = origin_rays(q[:7])
                rec = dict(arm=arm,site=site,frame=k,clock=clock,source_image=item['sha256'],
                           log=digest(logfile.read_bytes()),yaw=q[-1],world_height=xyz[2])
                rows.append(dict(rec,**{f'q{i}':v for i,v in enumerate(q[:7])}))
    if len(rows)//3+len(excluded)!=60:
        raise ValueError('denominator')
    return rows,excluded


def evaluate(rows):
    maps = {m['site']:(scene,leg) for m,scene,leg in panel()}
    data = []
    for start in range(0,len(rows),3):
        for signal in ('open','closed','occluded'):
            a,b = StationGate(),StationGate()
            for k,row in enumerate(rows[start:start+3]):
                scene,leg = maps[row['site']]
                pose = np.array([float(row[f'q{i}']) for i in range(7)])
                ms = int(row['clock'])
                base = render(scene,leg,[pose[0],pose[1],float(row['yaw'])],signal)
                if signal=='open' and digest(base.tobytes())!=row['source_image']:
                    raise ValueError('source drift')
                other = full(scene,leg,pose,signal)
                required='hold' if k!=2 or signal=='occluded' else 'review_'+signal
                data.append(dict(site=row['site'],arm=row['arm'],frame=k,signal=signal,stamp_ms=ms,
                                 plane=read_rgb(base)['reading'],rigid=read_rgb(other)['reading'],
                                 required=required,plane_review=a.sample(ms+100,True,ms,base)['decision'],
                                 rigid_review=b.sample(ms+100,True,ms,other)['decision'],
                                 plane_sha256=digest(base.tobytes()),rigid_sha256=digest(other.tobytes())))
    return data


def run(out,source=None):
    import csv
    if source is None:
        rows,excluded = inputs()
    else:
        with (source/'姿态原点.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        excluded = json.loads((source/'姿态指标.json').read_text())['excluded']
    out.mkdir(parents=True,exist_ok=False)
    _write(out/'姿态原点.csv',rows)
    results = evaluate(rows)
    _write(out/'姿态复验.csv',results)
    summary = dict(code=digest(Path(__file__).read_bytes()),plan=digest((HERE/'posture_plan.md').read_bytes()),
                   excluded=excluded,planned=60,runs=len(rows)//3,exposures=len(rows),
                   height_m=[min(float(r['world_height']) for r in rows),max(float(r['world_height']) for r in rows)],
                   pixel_disagreement=sum(r['plane']!=r['rigid'] for r in results),
                   review_count=len(results)//3,signals={})
    for signal in ('open','closed','occluded'):
        part = [r for r in results if r['signal']==signal and r['frame']==2]
        summary['signals'][signal] = dict(
            n=len(part),plane_correct=sum(r['plane_review']==r['required'] for r in part),
            rigid_correct=sum(r['rigid_review']==r['required'] for r in part),
            wrong_open=sum(r['rigid_review']=='review_open' and signal!='open' for r in part))
    print(summary)
    (out/'姿态指标.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
