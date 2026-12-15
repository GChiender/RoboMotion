"""Pair the raw full-route records. Re-fit the depth frames at the two known failures."""
from pathlib import Path
from unittest.mock import patch
import json,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from s2r_lighting import approach_run as aa,agent as parent
from .experiment import OLD,load,require,sha,GROUPS
from .context import HERE,write
from .rating import read,csv_out
from .measures import residual

def angles(root):
    result=[]
    with patch.dict(aa.VERSIONS,{'old':OLD,'new':root}):
        for site,step in [('W105',23),('W112',31)]:
            for phase in ('old','new'):
                r,arr,rel,_=aa.one(phase,site,'单穿',step)
                anchor=r[-1]['zero_ms']
                rows=[q for q in arr if q['step'] in (23,24)] if site=='W105' else rel
                require(len(rows)>=2,'missing decision')
                value=max(float(v['bound_deg']) for v in rows)
                result.append(dict(site=site,phase=phase,value=value,
                    points=[[int(z['read_ms']-anchor),float(z['bound_deg'])] for z in rows],
                    start=anchor,signed=r[-1]['signed_ms'],reason=r[-1]['reason'],trace=r[-1]['trace_sha256']))
    return result

def rear(job):
    root,r,phase,base=job
    s=r['site'];p=root/r['source']
    require(sha(p)==r['trace'] and sha(p.parent.parent/'hold.npz')==r['peaks'],'source')
    with np.load(p) as z,np.load(p.parent.parent/'hold.npz') as f:
        xy=np.vstack((z['warm'][-1,:2],z['plant'][:,:2]))
        v=f['peak_xy'][160:];w=f['peak_spin'][160:]
    a=int(r['seen_ms'])//20
    b=int(r['restart_ms'])//20
    same=int(base['quiet_ms'])//20+a
    require(r['seen_ms']==base['seen_ms'] and r['cmd_zero_ms']==base['cmd_zero_ms'] and
            b>same+10 and r['restart_ms']==base['restart_ms'],'different alarm schedule')
    st=residual(xy,v,w,a,b)
    require(st['quiet_ms']==int(r['quiet_ms']) and (st['bins']==0)==bool(int(r['continuity'])),'restart check')
    dz=int(r['cmd_zero_ms'])//20
    points=[[(i-a)*20,round(float(v[i])*1000,6)] for i in range(a+dz,b)]
    within=(v[same:b]<=.01)&(w[same:b]<=.05)
    return dict(site=s,phase=phase,**st,points=points,seen_ms=a*20,zero_ms=dz*20,elapsed_ms=(b-a)*20,
       shared_ok=int(within.all()),shared_peak=1000*float(max(v[same+10:b])),
       shared_shift_mm=1000*float(np.linalg.norm(xy[b]-xy[same+10])),
       shared_bins=int((~within[10:]).sum()),trace=r['trace'])

def compare(root,out):
    groups={g:read(out/(g+'.csv')) for g in GROUPS}
    rows=[];tasks=[]
    for g,items in groups.items():
        old=parent.read('改线'+g)
        for r,b in zip(items,old,strict=True):
            require(r['site']==b['site'] and r['reference']==b['trace'] and r['route']==b['route'] and
                    r['provider']==b['provider'] and r['old_pass']==b['qualified'],'job mismatch')
            rows.append(dict(scenario=g,site=r['site'],old_trace=b['trace'],new_trace=r['trace'],
                prior=b['qualified'],revised=r['qualified'],before=b['reason'],after=r['reason'],
                prefix_ms=r['prefix_ms'],first_edit=r['first_change_ms'],hip_ticks=r['hip_ticks'],
                brake_ticks=r['filter_ticks'],old_wall=b['wall_m'],new_wall=r['wall_m'],
                old_home_mm=b['home_mm'],new_home_mm=r['home_mm'],old_heading=b['heading_deg'],
                new_heading=r['heading_deg'],old_duration=b['end_ms'],new_duration=r['end_ms']))
            if g=='后向':tasks.extend([(OLD,b,'old',b),(root,r,'new',b)])
    with ThreadPoolExecutor(5) as pool:stops=list(pool.map(rear,tasks))
    data=dict(angles=angles(root),rear=stops)
    require(len(rows)==96 and len(stops)==64 and len(data['angles'])==4,'count')
    data=json.loads(json.dumps(data,allow_nan=False,ensure_ascii=False))
    write(out/'复盘.json',data)
    def table(key):return [{k:v for k,v in r.items() if k!='points'} for r in data[key]]
    for key,items in [('对照',rows),('余转',table('angles')),('回摆',table('rear'))]:
        csv_out(out/(key+'.csv'),items)
    write(out/'配对.json',dict(files={s:sha(out/s) for s in ('对照.csv','余转.csv','回摆.csv','复盘.json')},device=False))
    for g in GROUPS:
        vals=groups[g]
        print(g,{k:sum(int(r[k]) for r in vals) for k in ('complete','qualified','unknown','frames','extra')})
        print('review',[(r['site'],r['reason']) for r in vals if r['qualified']!='1'])
    for k in ('old','new'):
        rs=[z for z in stops if z['phase']==k]
        print(k,[max(r[j] for r in rs) for j in ('quiet_ms','after_peak','shift_mm','shared_shift_mm')],sum(r['shared_ok'] for r in rs))
    print('MATCH paired 96')
def render(data):
    tpl=Path(__file__).with_name('view.html').read_text()
    require(tpl.count('__DATA__')==1 and len(data['angles'])==4 and len(data['rear'])==64,'template')
    raw=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    return tpl.replace('__DATA__',raw)

if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
