"""Read-only offline proposal decision. No transport, motion or switching of providers."""
import csv,json,math,sys
from pathlib import Path
from hashlib import sha256
from io import StringIO
from .study import HERE,SITES,HOME,require,sha
from .verdict import gate

DIGEST='6889c04cf90d4a909df70e5ee639d5f2a3caa78d7c1597e965cd730ced1751a5'
FILES=('plan.md','地图/地图.json','宽带/设计.json','宽带核验/任务.csv','汇总/路线.csv')


def evidence(site):
    index=Path(__file__).with_name('pins.json')
    data=index.read_bytes()
    require(sha256(data).hexdigest()==DIGEST,'pin')
    pins=json.loads(data)
    def read(name):
        f=HERE/name
        if f.resolve()!=f:raise ValueError(name)
        raw=f.read_bytes()
        if sha256(raw).hexdigest()!=pins[name]:raise ValueError(name)
        if name.endswith('.csv'):return list(csv.DictReader(StringIO(raw.decode('utf-8-sig'))))
        if name.endswith('.json'):return json.loads(raw)
    _,maps,cfg,rows,plans=map(read,FILES)
    rows=[r for r in rows if r['site']==site]
    route,=[r for r in plans if r['site']==site]
    reason=gate(rows)
    if (cfg['maps']!=maps or cfg['home']!=HOME or cfg['layout']!='buffer' or not cfg['closures'][site]['legs']
            or route['device']!='0' or route['decision']!=reason or len(rows)!=7 or
            route['approved']!=str(int(reason=='OFFLINE_ONLY')) or len({r['provider'] for r in rows})!=1):
        raise ValueError('inconsistent evidence')
    for r in rows:
        k,a=r['kind'],r['arm']
        p=HERE/'宽带'/k/a
        for f,h in [(HERE/r['source'],r['trace']),(p/(site+'-body.npz'),r['pose']),(p/(site+'-gate.json'),r['gate_sha'])]:
            if f.resolve()!=f or not f.is_relative_to(p) or sha(f)!=h:raise ValueError('receipt')
    return reason,rows[0]['provider']


def request(site,pose):
    def decision(reason,provider=None):
        return dict(site=site,pose=pose if reason!='INVALID_POSE' else None,provider=provider,device=False,started=False,
             reason=reason,result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW')
    if site not in SITES:return decision('UNKNOWN')
    if type(pose) not in (tuple,list) or len(pose)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in pose):
        return decision('INVALID_POSE')
    if math.dist(pose[:2],HOME)>.08:return decision('HOME_POSITION')
    if abs(math.remainder(pose[2],360))>5:return decision('HOME_HEADING')
    try:return decision(*evidence(site))
    except (OSError,TypeError,ValueError,KeyError,IndexError,OverflowError,csv.Error,RuntimeError,AssertionError):
        return decision('EVIDENCE')


if __name__=='__main__':
    try:pose=list(map(float,sys.argv[2:]))
    except ValueError:pose=None
    result=request(sys.argv[1] if len(sys.argv)>1 else None,pose)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    raise SystemExit(0 if result['result']=='OFFLINE_ONLY' else 3)
