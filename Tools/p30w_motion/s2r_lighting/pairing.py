"""Duration-weighted over-trigger rates, keeping unclosed holds in the numerator."""
from pathlib import Path
from statistics import median
import sys
from s2r_earlystop.grade import csv_out,read
from s2r_scenecam import agent as old
from .run import PRIOR,GROUPS,require,sha
from .context import write

def totals(rows):
    if (not rows or any(int(r['end_ms'])<=0 for r in rows)
            or len({r['site'] for r in rows})!=len(rows)):
        raise ValueError('duration or duplicate')
    def count(k):return sum(int(r[k]) for r in rows)
    recovered=count('extra')
    terminal=count('terminal')
    duration=count('end_ms')
    return dict(tasks=len(rows),duration_ms=duration,pairs=count('frames'),complete=count('complete'),
                qualified=count('qualified'),invalid=count('unknown'),affected=sum(int(r['unknown'])>0 for r in rows),
                restarts=count('restarts'),recovered=recovered,terminal=terminal,wait_ms=count('wait_ms'),
                extra_per_hour=round((recovered+terminal)*3600000/duration,5))

def archived(g):
    stats={v['site']:v for v in read(PRIOR.parent/'edge/正式/任务.csv') if v['group']==g}
    for row in old.read(g):
        edge=stats[row['site']]
        require(edge['trace_sha']==row['trace'] and edge['invalid']==row['unknown'],'edge proof')
        yield dict(row,extra=int(edge['linked']),terminal=int(bool(edge['terminal'])),wait_ms=int(edge['linked_ms']))

def compare(root,out):
    summaries=[];details=[];jobs={}
    for g in GROUPS:
        data={'原图':list(archived(g)),'光照':read(root/'核验'/(g+'.csv')),
              '改线':read(root/'改线/核验'/(g+'.csv'))}
        for mode,table in data.items():
            require(len(table)==32,'missing jobs')
            summaries.append(dict(mode=mode,scenario=g,**totals(table)))
        for original,lit,revised in zip(*data.values(),strict=True):
            s=lit['site']
            require(original['site']==s==revised['site'] and original['route']==lit['route'] and
                    original['trace']==lit['reference'] and lit['trace']==revised['reference'] and
                    lit['provider']==revised['provider']==original['provider'],'attribution')
            require(lit['route']!=revised['route'],'plan unchanged')
            pair=dict(scenario=g,site=s,provider=lit['provider'])
            for prefix,r in zip(['base','lit','new'],(original,lit,revised)):
                for field in ['end_ms','trace','reason','qualified','unknown','extra','wait_ms','terminal','wall_m','signed','restarts']:
                    pair[prefix+'_'+field]=r[field]
            pair.update(light_match_ms=lit['prefix_ms'],route_match_ms=revised['prefix_ms'],
                        turn_ms=revised['switch_ms'],old_lens_m=revised['reference_lens_m'],new_lens_m=revised['rear_lens_m'],
                        old_path=lit['route'],new_path=revised['route'])
            details.append(pair)
            for mode,r in zip(data,(original,lit,revised)):
                jobs.setdefault((s,mode),{})[g]=r
    grouped=[]
    for (s,mode),variants in sorted(jobs.items()):
        require(set(variants)==set(GROUPS),'scenario')
        rs=list(variants.values())
        grouped.append(dict(site=s,mode=mode,all_three=int(all(int(r['qualified']) for r in rs)),
                completed=sum(int(r['complete']) for r in rs),passed=sum(int(r['qualified']) for r in rs),
                failed='|'.join(g for g,r in variants.items() if not int(r['qualified']))))
    files={}
    for k,v in [('逐条',details),('逐图',grouped),('频率',summaries)]:
        f=out/(k+'.csv')
        csv_out(f,v);files[f.name]=sha(f)
    write(out/'配对.json',dict(device=False,files=files))
    for r in summaries:print(r['mode'],r['scenario'],r['qualified'],r['complete'],r['invalid'],r['extra_per_hour'])
    for k in ('原图','光照','改线'):print(k,'all',sum(r['all_three'] for r in grouped if r['mode']==k))
    for g in GROUPS:
        x=[r for r in details if r['scenario']==g and r['turn_ms']]
        if x:
            print(g,len(x),[(k,min(float(r[k]) for r in x),median(float(r[k]) for r in x)) for k in ('old_lens_m','new_lens_m')])
    print('MATCH',len(details),len(grouped))

if __name__=='__main__':
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
