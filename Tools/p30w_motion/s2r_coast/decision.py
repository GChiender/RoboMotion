"""Evidence-only patrol proposals. No online provider, device interface or actuation."""
from pathlib import Path
import json,sys,math
from s2r_sweep.verdict import gate
from s2r_sweep.layout import HOME,SITES as TRAIN
from .maps import SITES
from .proof import read,require,OLD,sha,HERE

PIN='47c21bfb3a1c2e7b40bb9dacbf28a8cbe26f5cdc4de13d26af68d8a74921342a'
BASE=OLD.parents[1]

def decide(site,rows):
    if any(str(r.get('device'))!='0' or r.get('site')!=site for r in rows):return 'EVIDENCE'
    if site in SITES:
        if (len(rows)!=3 or {r['strategy'] for r in rows}!={'straight','pulse','predict'}
              or any((r['kind'],r['phase'],r['plan'])!=('avoid_clear','empty','new') for r in rows)):
            return 'INCOMPLETE'
        return 'EMPTY_ONLY'
    if site not in TRAIN:return 'UNKNOWN'
    return gate(rows)


def check(site):
    path=Path(__file__).with_name('pins.json')
    require(path.resolve()==path and sha(path)==PIN,'pins')
    files=json.loads(path.read_text())
    def pinned(name):
        f=HERE/'汇总'/(name+'.csv')
        require(f.resolve()==f and sha(f)==files[name],'digest')
        return [r for r in read(f) if r['site']==site]
    row,=pinned('调度')
    if site in SITES:
        cases=pinned('积分')
        prefix='视觉/余转与预警01/'
    else:
        cases=[r for r in pinned('全组') if r['plan']=='buffer']
        prefix=''
    result=decide(site,cases)
    require(row['decision']==result and row['device']=='0' and
        int(row['passed'])==sum(int(x['chosen']) for x in cases) and int(row['tests'])==len(cases),'evidence')
    for r in cases:
        p=BASE/(prefix+r['source'])
        require(p.resolve()==p and p.is_relative_to(BASE) and sha(p)==r['trace'],'trajectory')
    return result,len(cases),int(row['passed'])


def request(site,pose):
    def result(reason,count=0,passed=0):
        return dict(site=site,device=False,started=False,reason=reason,cases=count,passed=passed,
            result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW')
    if site not in SITES and site not in TRAIN:return result('UNKNOWN')
    if type(pose) not in (tuple,list) or len(pose)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in pose):
        return result('INVALID_POSE')
    if math.dist(pose[:2],HOME)>.08:return result('HOME_POSITION')
    if abs(math.remainder(pose[2],360))>5:return result('HOME_HEADING')
    try:return result(*check(site))
    except (ValueError,TypeError,KeyError,RuntimeError,OSError,AssertionError):return result('EVIDENCE')


if __name__=='__main__':
    try:pose=list(map(float,sys.argv[2:]))
    except ValueError:pose=None
    v=request(sys.argv[1] if len(sys.argv)>1 else '',pose)
    print(json.dumps(v,ensure_ascii=False))
    sys.exit(0 if v['result']=='OFFLINE_ONLY' else 3)
