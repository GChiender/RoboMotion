"""Preflight uses a pinned offline assessment, no world time, scripted target or controller."""
import csv,io,json,sys
from hashlib import sha256
from pathlib import Path
from .study import LAGS,HERE


def assess(known,route,sensor,healthy,coverage,complete_jobs,ordinary):
    checks=((known,'unverified'),(route,'no_route'),(sensor=='wide','sensor'),
            (healthy,'unavailable'),(coverage,'short'),(complete_jobs,'failed_trials'),(ordinary,'route_history'))
    return next((label for flag,label in checks if flag is not True),'OFFLINE_ONLY')


def complete(rows):
    needed={(side,n) for side in ('plus','minus') for n in LAGS}|{('clear',0)}
    return (len(rows)==len(needed)==len({r['kind'] for r in rows}) and len({r['site'] for r in rows})==1
            and {(r['side'],int(r['lead_ms'])) for r in rows}==needed
            and all(r['sensor']=='wide' and int(r['accepted'])==1 for r in rows))


def read_verified(root,pins):
    content={}
    for name in ('路线','调度','任务'):
        path=root/(name+'.csv')
        if path.is_symlink():raise ValueError('unexpected link')
        payload=path.read_bytes()
        if sha256(payload).hexdigest()!=pins[name]:raise ValueError('evidence changed')
        content[name]=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    return content


def review(content,site,sensor,healthy):
    routes=[r for r in content['路线'] if r['site']==site]
    if len(routes)!=1:return 'unverified'
    info,=routes
    schedule=[r for r in content['调度'] if r['site']==site and r['sensor']=='wide']
    trials=[r for r in content['任务'] if r['site']==site and r['sensor']=='wide' and r['layout']=='new']
    coverage=len(schedule)==19 and all(r['decision']=='exact' and int(r['started'])==1 for r in schedule)
    status=assess(True,info['connected']=='1',sensor,healthy,coverage,complete(trials),info['ordinary']=='7')
    if status=='OFFLINE_ONLY' and info['verdict']!='OFFLINE_ONLY':return 'inconsistent'
    return status


def check(site,sensor,healthy):
    from .pins import DIGESTS
    try:
        return review(read_verified(HERE/'核验',DIGESTS),site,sensor,healthy)
    except (OSError,KeyError,ValueError,csv.Error):return 'unverified'


if __name__=='__main__':
    args=sys.argv[1:]
    if not 1<=len(args)<=3:raise SystemExit('dispatch SITE [wide|native|screen] [offline-ok]')
    status=check(args[0],args[1] if len(args)>1 else None,len(args)==3 and args[2]=='offline-ok')
    print(json.dumps(dict(site=args[0],started=False,device=False,status=status,
         decision='OFFLINE_ONLY' if status=='OFFLINE_ONLY' else 'REVIEW')))
    raise SystemExit(0 if status=='OFFLINE_ONLY' else 3)
