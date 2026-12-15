"""Offline Agent queue for U801-U832."""
from pathlib import Path
import base64
import csv
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_coast.fleet import mission,route,dispatch,ledger,footprint,normalized
from s2r_refuge.planner import allowed

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT/'unit_tests/task_p30w_s2r_coasting'
MAIN = HERE/'main'
SITES = ['U'+str(j) for j in range(801,833)]
BAND = [3.,2.,6.2,9.2,1.]


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def tasks(scene,legs):
    need(scene['id'] in SITES and len(legs)==4 and len(scene['points'])==3 and
         allowed(scene,BAND,legs) and legs[-1][-2:]==[[.8,5.6],[1.8,5.6]],'route')
    return sum(map(len,legs))+3


def design():
    maps,paths,meta = (MAIN/'地图'/n for n in ('地图.json','路线.json','布局.csv'))
    source = MAIN/'留图/设计.json'
    parent = json.loads(source.read_bytes())
    ref = parent['plans']['U']
    scenes = json.loads(maps.read_bytes())
    legs = json.loads(paths.read_bytes())
    with meta.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    need(parent['device'] is False and scenes==ref['maps'] and list(scenes)==list(legs)==SITES and
         [r['site'] for r in rows]==SITES and len({normalized(s) for s in scenes.values()})==32,'map roster')
    for p in (maps,paths,meta):
        need(sha(p)==parent['extra']['extra'][p.relative_to(ROOT).as_posix()],'input fingerprint')
    for r in rows:
        sid = r['site']
        scene = scenes[sid]
        plan = ref['closures'][sid]
        need(plan['legs']==legs[sid] and plan['reservation']==BAND and scene['id']==sid and
             r['grid_cm']==footprint(scene) and tasks(scene,legs[sid])==int(r['buffer_tasks']),'plan mismatch')
    files = [maps,paths,meta,source,Path(__file__),HERE/'queue/plan.md',
             *(Path(m.__file__) for m in (mission,route,dispatch,ledger)),
             mission.BASE/'转向模型/model_v2.json',mission.BASE/'运动策略/policy.json',
             *(dispatch._AGENT/(n+'.py') for n in ('engine','interlocks','router','protocol'))]
    identity = {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p):sha(p) for p in files}
    return dict(maps=scenes,routes=legs,inputs=identity,device=False,authorized=False,model='SE2',
                jobs=[[site,case] for site in SITES for case in ledger.CASES])


def decode(row):
    raw = base64.b64decode(row['data'],validate=True)
    need(digest(raw)==row['sha256'],'payload hash')
    return raw


def run(job):
    dest,scene,legs,case = job
    sid = scene['id']
    with patch.object(mission,'itinerary',lambda s: legs if s==scene else None):
        result = mission.simulate(scene,case,dest)
    job_id = sid+'-'+case
    raw = gzip.decompress((dest/(job_id+'.json.gz')).read_bytes())
    need(json.loads(raw)['result']==result,'result fingerprint')
    print(job_id,result['status'],result['reason'],result['passed'],round(result['ms']/1000,2),flush=True)
    return digest(raw)


def launch(dest,n):
    need(0<n<=6,'workers')
    cfg = design()
    dest.mkdir()
    for site in SITES:
        (dest/site).mkdir()
    (dest/'设计.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    jobs = [(dest/sid,cfg['maps'][sid],cfg['routes'][sid],case) for sid,case in cfg['jobs']]
    with ProcessPoolExecutor(n) as pool:
        hashes = list(pool.map(run,jobs))
    need(cfg==design(),'input drift')
    (dest/'回执.json').write_text(json.dumps(hashes,indent=2)+'\n')


if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]))
