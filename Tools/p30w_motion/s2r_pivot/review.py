"""Read-only reconciliation of offline receipts. No command or resume path."""
import csv,sys
from pathlib import Path
from .context import HERE,load
from .free import require,sha
from s2r_sweep.clock_review import table
PIN='612a8c9840ce03d6348875fc20d4420b968e5291d1ef7ab19d8ba274d3e3e67a'

def identify(key,idx,*states):
    candidate=f'{key}:0:{idx}'
    require(len(states)==2 and all(s['active']==candidate and s['key']==key and s['cursor']==idx and
        s['fault']=='lost_connected' for s in states),'state disagreement')
    return candidate

def records(src):
    path=src/'核验.csv'
    require(sha(path)==PIN,'unexpected run')
    with path.open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            site,case,delay=(row[k] for k in ('site','phase','duration_ms'))
            p=src/(site+'-'+case+'-'+delay+'.json')
            require(sha(p)==row['digest'],'missing evidence')
            payload=load(p)
            key=site+'-'+case+':P30W:1'
            idx=int(row['restored_index'])
            active=identify(key,idx,payload['checkpoint'],payload['state'])
            events=payload['events']
            require(len(events)==36 and all(e['status']=='REVIEW' and e['index']==idx and not e['permit']
                   and not e['done'] and not e['complete'] for e in events) and
                   all(e['action_id']==active for e in events[:20]) and events[20]['ms']==events[0]['ms']+4000,'review')
            item=payload['state']['queue'][0]
            target='return_home' if item['skill']=='return_home' else item['target']
            yield dict(site=site,phase=case,duration_ms=int(delay),pending=active,cursor=idx,
                duplicate_cursor=payload['duplicate']['index'],adapter=events[20]['action_id'] or 'missing',
                target=target,stop_ms=int(row['stop_ms']),status='REVIEW',
                permit=0,executed=0)

def show(site,phase,delay):
    r,=[r for r in records(HERE/'重连') if (r['site'],r['phase'],str(r['duration_ms']))==(site,phase,delay)]
    print(f"{site}  {phase}  断线 {delay} ms  |  模拟停稳 {r['stop_ms']} ms  |  保持复核")
    print(f"数据库待核动作 {r['pending']}  目标 {r['target']}")
    print(f"重启后适配器编号 {r['adapter']}  重放游标 {r['duplicate_cursor']}  账本游标 {r['cursor']}")
    print('只读核对，未授权续走，未发送动作。')

if __name__=='__main__':
    if sys.argv[1]=='table':
        dest=Path(sys.argv[3])
        dest.mkdir()
        table(dest,'待核',list(records(Path(sys.argv[2]))))
    elif sys.argv[1]=='show':show(*sys.argv[2:])
    else:raise SystemExit(2)
