"""Hold the monitor fixed and challenge the other 60 known maps. Archive all failures."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_drift import recheck as q,audit
from s2r_drift.run import load,sha,write,g,require
from s2r_dispatch.collate import csv_out

def trial(job):
    try:
        result=q.run(job)
        return dict(result=result)
    except Exception as e:
        return dict(error=type(e).__name__+' '+str(e),input=job[2:])

def run(data,source,cam,previous,out):
    g.d.offline()
    q.s.NOISE,noise=q.s.idle(data)
    q.s.m.parent.route.original(cam)
    maps=load(source/'全部地图.json')
    earlier={k:v for k,v in maps.items() if k<'P81'}
    require(len(earlier)==len({r['hash'] for r in earlier.values()})==60,'sites')
    prior=load(previous/'持续检查/冻结.json')
    for filename,h in prior['code'].items():
        require(sha(Path(q.__file__).with_name(filename))==h,'changed code')
    require(prior['source']==sha(data) and sha(source/'SHA256SUMS')==q.s.m.OLD,'source')
    jobs=[(k,'DW',m,c) for c in ('common','common_slow') for k in sorted(earlier) for m in ('sr9','fit1')]
    out.mkdir()
    write(out/'design.json',dict(grid=jobs,script=sha(Path(__file__)),s3=sha(previous/'持续检查/冻结.json'),
        scope='earlier layout regression only. Count pre-injection stops separately. No new physical data.',
        tests='all 60 historical layouts, down 2.25 degrees, same default band, two models, two friction changes'))
    for c in ('common','common_slow'):
        folder=out/c/'common'/'bounded'
        (folder/'DW'/'ramp').mkdir(parents=True)
        write(folder/'地图.json',earlier)
    with ProcessPoolExecutor(14) as pool:
        entries=list(pool.map(trial,[(out,cam,*job) for job in jobs]))
    write(out/'runs.json',entries)
    issues=[v for v in entries if 'error' in v]
    print('attempts',len(entries),'errors',len(issues),issues[:3],flush=True)

def review(source,cam,out):
    g.d.offline()
    maps=load(source/'全部地图.json')
    jobs=load(out/'design.json')['grid']
    rows=load(out/'runs.json')
    check=[]
    for key,entry in zip(jobs,rows,strict=True):
        if 'error' in entry:continue
        r=entry['result']
        require(key==[r['row'][k] for k in ('site','surface','model')]+[r['trial']],'matrix')
        check.append((out,maps,cam,'持续检查',r))
    with ProcessPoolExecutor(12) as pool:reports=list(pool.map(audit.check,check))
    csv_out(out/'check.csv',[v[0] for v in reports])
    print('verified',len(reports),'of',len(jobs))

if __name__=='__main__':
    if sys.argv[1]=='run':run(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=='review':review(*map(Path,sys.argv[2:]))
