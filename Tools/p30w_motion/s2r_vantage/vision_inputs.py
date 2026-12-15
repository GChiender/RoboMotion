"""Pinned and local-only timing measurements. Do not open any model, frame or device."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from .vision_clock import MS,check

LAB=(Path.home() / 'Workspace/RoboDog/实验')
BASE=LAB/'P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉'
D=BASE/'本台图像时序01'
SIM=BASE/'盲口绕行01'
V=LAB/'P30W双RGB_20261211/v10'
PINS={D/'SHA256SUMS':'c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6',
      SIM/'SHA256SUMS':'320a26cb7ec4b7c123bc601cbe5fe5c3c9616f3983119f559eef5751be5b5048',
      V/'timing.json':'c05697758f7e319bf1221c7a10f7313a81503e05dcca53c6a82365cf09ad98c7',
      V/'results.json':'37db9d672bc9245cb609e62f80a0b8de7812a764fc5937fa56d92f9b10dc3b4e',
      V/'checks.json':'5d567b57e4e79ff417c641ada4a57918a2b2a5356adcd4abf03c090fee0aef73',
      V/'scored.jsonl':'73242dfd1e3814cca57f88c8034a74a9b22e624818de78dcffda36c536cb30a6',
      V/'复跑与验收.txt':'8e159a5a64530a6e77bc56f60e8a7e462df82c0bcb1c6da45cc4178272ef8144'}
SIZE=146
STAMPS=[(i*100-604)*MS for i in range(SIZE)]
REC={}

def load(p):return json.loads(p.read_text())
def lines(p):return [json.loads(k)for k in p.read_text().splitlines()]
def verify(p,expected=None):
    if expected is None:expected=PINS[p]
    with p.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    check(expected==digest,'bad '+p.name)
    REC[str(p.relative_to(LAB))]=digest
    return p

def audit():
    for p in PINS:verify(p)
    for d in (D,SIM):
        for line in (d/'SHA256SUMS').read_text().splitlines():
            h,s=line.split('  ',1)
            PINS[d/s]=h
    check(load(verify(SIM/'复验/设计.json'))['source']==PINS[D/'SHA256SUMS'],'clock profile')
    inputs=load(verify(D/'inputs.json'))['lab']
    for k in ('policy10.py','verified.json'):
        p=V/k
        verify(p,inputs[str(p.relative_to(LAB))])
    score=lines(V/'scored.jsonl')
    actual=load(V/'results.json')['groups']['P30W']['V10']
    hits=sum(len(r['V10']['hit'])for r in score)
    missed=sum(len(r['V10']['miss'])for r in score)
    extra=sum(len(r['V10']['fp'])for r in score)
    check(len(score)==96 and (hits,missed,extra)==(actual['hit'],actual['miss'],actual['fp'])==(73,9,5),'score')
    check(hits+missed==sum(len(r['gt'])for r in score) and load(V/'checks.json')['total']==4222,'counts')
    keys=[[r['camera'],r['segment'],r['idx']]for r in score]
    check('步控_20261212T022002_376950376Z' in (V/'复跑与验收.txt').read_text(),'session')
    tests={}
    for name,d in load(V/'timing.json').items():
        v=load(verify(V/('bench_'+name+'.json'),d['sha']))
        for k,h in v['source'].items():verify((V/k).resolve(),h)
        rows=v['rows']
        targets=[r for r in rows if r['target']]
        check(not v['diff'] and all(a['t1']<=b['t0']for a,b in zip(rows,rows[1:])),'timer order')
        check(all(0<r['ms'] and abs((r['t1']-r['t0'])*1000-r['ms'])<1e-6 for r in rows),'timer')
        if name.endswith('full'):
            check(len(rows)==2112 and len(targets)==2110 and
                all((len(r['keys'])==2)==r['target'] for r in rows),'two cameras')
        else:
            check(len(rows)==576 and len(targets)==144,'bench length')
            for turn in range(3):
                batch=[r for r in rows if r['turn']==turn]
                check([k for r in batch if r['target']for k in r['keys']]==keys and len(batch)==192,'same keys')
        p95=float(np.percentile([r['ms'] for r in targets],95))
        check(abs(p95-d['target']['p95'])<1e-6,'benchmark')
        tests[name[4:]]=rows
    return actual,tests


def physical():
    allrows=lines(verify(D/'full.jsonl'))
    gpu=lines(verify(D/'gpu.jsonl'))
    check(len(allrows)==len(gpu)==5301,'D count')
    out=[]
    for i in range(1,SIZE+1):
        r,g=allrows[i],gpu[i]
        rx=r['received_ns']
        check(r['seq']==g['seq']==i and max(g['due'])==rx and r['ready_ns']==g['done']
              and rx<=max(g['end'])<=g['infer']<=g['first'][0]<=g['first'][1]<=g['done'],'D time')
        check(r['strict_links'] and r['invalid']==(['capture_gap'] if i==1 else []),'D coverage')
        check([v['sha256']for v in g['views']]==[v['sha256']for v in r['views']],'frame synchronization')
        out.append(dict(seq=i,guard=r['conversion_ns'],ingress=rx-r['stamp_ns'],
                        prep=g['infer']-rx,service=g['done']-rx,
                        first0=g['first'][0]-rx,first1=g['first'][1]-rx,invalid='|'.join(r['invalid'])))
    return out


def jobs():
    cfg=load(verify(SIM/'复验/设计.json'))
    check(cfg['settings']==[36,80],'revision')
    with verify(SIM/'核验/任务.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f)if r['branch']in ('avoid','around') and r['target']=='1']
    check(len(rows)==len({(r['site'],r['kind'])for r in rows})==42,'jobs')
    for r in rows:
        tr=verify(SIM/r['source'])
        check(PINS[tr]==r['trace'] and r['first_ms']=='3000' and r['horizon_ms']=='14000','task')
        gate=verify(SIM/'复验'/r['kind']/'lookout'/(r['site']+'-gate.json'))
        check(PINS[gate]==r['gate_sha'],'gate')
        with np.load(verify(tr.parents[1]/'async.npz')) as z:
            captures=z['capture'][:SIZE]
            updates=z['updates'][:730]
        check(np.array_equal(captures[:,0],np.arange(SIZE)) and np.array_equal(captures[:,2],STAMPS)
              and (captures[:,6]==1).all(),'capture clock')
        with np.load(tr) as z:
            obs=z['observations'][:700]
            check(np.array_equal(obs[:,[0,15,16,12]],updates[30:,[0,1,2,5]]) and
                np.array_equal(1-obs[:,11],updates[30:,6]),'decision time')
        yield r,captures,updates,load(gate),cfg['home']
