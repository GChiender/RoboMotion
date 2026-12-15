"""Offline handoff comparison."""
import json
from pathlib import Path
import sys
import numpy as np
from .trial import HERE,OLD,pinned,sha,load,read

STEPS = dict(T702=27,T714=27,S604=24)
LABELS = dict(pulse='限时差动',fast='减速 0.12 m/s',mid='减速 0.10 m/s',slow='减速 0.08 m/s',
              short='切换 60 ms',even='切换 120 ms',long='切换 240 ms')
HIP = tuple(w+'_hip_joint' for w in ('FL','FR','RL','RR'))


def require(ok,label):
    if not ok:
        raise ValueError(label)


def bounds(active,step,index):
    """Follow the same stop across any dispatch boundary. Exclude the next active tick."""
    active = np.asarray(active,dtype=bool)
    step = np.asarray(step)
    require(active.ndim==1 and step.shape==active.shape,'clock')
    hits = np.flatnonzero(active & (step==index))
    require(len(hits)>0 and hits[-1]+1<len(active) and not active[hits[-1]+1],'no sustained stop')
    start = int(hits[-1]+1)
    later = np.flatnonzero(active[start:])
    return start,start+int(later[0]) if len(later) else len(step)


def inventory(root):
    hashes = pinned()
    table = '汇总/积分.csv'
    require(sha(OLD/table)==hashes[table],'baseline table')
    rows = {}
    sources = [(OLD,table,['pulse']), (root,'减速核验/任务.csv',['fast','mid','slow']),
               (root,'切换核验/任务.csv',['short','even','long'])]
    for folder,label,modes in sources:
        for row in read(folder/label):
            site,mode = row['site'],row['strategy']
            if site not in STEPS or mode not in modes or row['kind']!='avoid_clear':
                continue
            if row['plan']!=('standard' if site=='S604' else 'new'):
                continue
            require((site,mode) not in rows and row['phase']=='empty','duplicate record')
            path = folder/row['source']
            require(path.name=='trace.npz' and path.resolve().is_relative_to(folder.resolve()),'source')
            review = path.with_name('review.json')
            if folder==OLD:
                require(row['trace']==hashes[row['source']] and
                        sha(review)==hashes[review.relative_to(OLD).as_posix()],'sealed baseline')
            else:
                require(row['baseline']==rows[site,'pulse'][0]['trace'],'wrong parent')
            require(sha(path)==row['trace'],'trajectory')
            rows[site,mode] = row,path
    require(set(rows)=={(s,m) for s in STEPS for m in LABELS},'incomplete selection')
    return rows


def extract(row,path):
    site,mode = row['site'],row['strategy']
    doc = load(path.with_name('review.json'))
    result = load(path.parent.parent/'result.json')
    idx = STEPS[site]-1
    require(site==doc['layout']==result['site'] and doc['reason']==row['reason'] and
            result['decision']==sha(path.with_name('review.json')) and result['npz']==row['trace'],'identity')
    with np.load(path,allow_pickle=False) as z:
        cmd,obs,mit,plant,warm = z['command'],z['observations'],z['mit'][:,:4,0],z['plant'],z['warm']
        n = len(cmd)
        require(tuple(z['axis'][:4])==HIP and mit.shape==(n,4) and len(obs)==len(plant)==n and
                np.array_equal(obs[:,0],np.arange(n)*20) and doc['events'][-1]['ms']==n*20==int(row['end_ms']) and
                all(np.isfinite(x).all() for x in (cmd,obs,mit,plant)),'trajectory clock')
    raw = mit
    if row.get('raw'):
        folder = next(f for f in path.parents if f.name=='lookout')
        leg = folder/(site+'-raw.npz')
        require(sha(leg)==row['raw'],'raw leg')
        with np.load(leg,allow_pickle=False) as z:
            raw = z['leg'][160:,:4]
        require(raw.shape==mit.shape and np.isfinite(raw).all(),'raw clock')
    active = abs(cmd).max(axis=1)>1.e-10
    start,end = bounds(active,obs[:,1],idx)
    require(start>10 and end-start>20 and not cmd[start:end].any(),'transition')
    t0 = start*20
    # Row i is a command for [20i,20i+20). Plant row i-1 is its pre-command state.
    w,x,y,q = plant[:,3:7].T
    yaw = np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q))
    yaw = np.unwrap(yaw[start-11:end])
    change = np.rad2deg(yaw-yaw[10])
    selection = slice(start-10,end)
    samples = np.column_stack((obs[selection,0]-t0,change[:-1],plant[start-11:end-1,12],
                               obs[selection,5],mit[selection],raw[selection]))
    review = next((e['ms']-t0 for e in doc['events'] if e['status']=='REVIEW'),None)
    ack = next((e['ms']-t0 for e in doc['replies'] if e['index']==idx and e['accepted']),None)
    passed = bool(int(row['chosen']))
    require(passed==(doc['reason']=='complete')==(review is None) and
            (ack is None or 0<=ack<=(end-start)*20) and
            (review is None or 0<=review<=(end-start)*20),'outcome')
    geometry = next((e['result'] for e in doc['geometry'] if t0<=e['ms']<=20*end),None)
    geo = geometry['error_deg']+geometry['yaw_pad_deg'] if geometry else None
    bound = np.rad2deg(yaw[10]-doc['tasks'][idx][2])
    spin = abs(plant[start-1:end,12])
    run = dict(spin=float(spin.max()),spin_ms=20*int(spin.argmax()),label=LABELS[mode],mode=mode,passed=passed,reason=doc['reason'],trace=row['trace'],
               source=row['source'],steps=len(doc['replies']),total=len(doc['tasks']),time=n*.02,
               ack=ack,review=review,zero=t0,until=(end-start)*20,initial=float((bound+180)%360-180),
               jump=float(abs(mit[start]-mit[start-1]).max()),peak=float(abs(change[10:]).max()),
               arrival=geo,terminal=float(change[-1]),samples=np.round(samples,7).tolist())
    return run,doc['tasks'],warm


def collect(root):
    rows = inventory(Path(root))
    groups = []
    for site,step in STEPS.items():
        cases = []
        for mode in LABELS:
            item,plan,initial = extract(*rows[site,mode])
            if not cases:
                anchor,first = plan,initial
            require(plan==anchor and np.array_equal(first,initial),'mismatched plan or warm state')
            cases.append(item)
        groups.append(dict(site=site,step=step,runs=cases))
    return groups


def embed(data):
    tpl = Path(__file__).with_suffix('.html').read_text()
    require(tpl.count('__HANDOFF__')==1,'template')
    text = json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return tpl.replace('__HANDOFF__',text.replace('<',r'\u003c'))


def render(root):
    return embed(collect(root))


if __name__=='__main__':
    page = render(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x',encoding='utf-8') as f:
        f.write(page)
