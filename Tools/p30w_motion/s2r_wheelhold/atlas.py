"""Portable, read-only comparison of measured and simulated lateral onsets."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_wheelhold/main'
CLIPS = ('左横移_003','左横移_005','右横移_001','右横移_002')
WHEELS = ('FL','FR','RL','RR')
AXES = [f'{w}_{part}_joint' for w in WHEELS for part in ('hip','thigh','calf','foot')]
STATES = ('within','outside','uncertain','unknown')
WINDOWS = ('entry','active','stop','post')
FIELDS = ('leg','wheel','gyro','yaw_deg','tilt_deg')


def check(ok,what):
    if not ok:raise ValueError(what)


def index(path,arm,clips,keys):
    result={}
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['arm']!=arm:continue
            key=tuple(r[k] for k in ('clip',*keys))
            check(key not in result and key[0] in clips,'duplicate or invalid clip')
            result[key]=r
    return result


def num(s):
    if s=='':return None
    v=float(s)
    check(math.isfinite(v),'nonfinite')
    return v


def check_edge(row,strict):
    keys=(('real','sim','real_ms','sim_ms','low_ms','high_ms','screen') if strict else
          ('real_status','same_status','real_hi_ms','same_hi_ms','lo_ms','hi_ms','screen4'))
    a,b,r,s,lo,hi,status=(row[k] for k in keys)
    r,s,lo,hi,e=map(num,(r,s,lo,hi,row['error_ms']))
    check((r is not None)==(a=='observed') and (s is not None)==(b=='observed'),'timestamps')
    if r is None or s is None:
        check(status=='unknown' and lo is hi is e is None,'censored result')
    else:
        check(lo<=e<=hi and abs(e-(s-r))<1e-8,'difference')
        if not strict:
            check(row['relative_to']=='SE2_on' and
                math.isclose(lo,float(row['same_lo_ms'])-r,abs_tol=1e-8) and
                math.isclose(hi,s-float(row['real_lo_ms']),abs_tol=1e-8),'brackets')
        expected='within' if -4<=lo<=hi<=4 else 'outside' if lo>4 or hi< -4 else 'uncertain'
        check(status==expected,'wrong screening result')
    return dict(real=r,sim=s,real_status=a,sim_status=b,delta=e,lo=lo,hi=hi,status=status)


def details(root,arm):
    result={}
    for directory,names in [('左移',CLIPS[:2]),('右移',CLIPS[2:])]:
        folder=root/directory
        e=index(folder/'边沿.csv',arm,names,['channel'])
        w=index(folder/'各轮.csv',arm,names,['wheel','threshold'])
        m=index(folder/'评估.csv',arm,names,[])
        t=index(folder/'时段.csv',arm,names,['window'])
        p=index(folder/'预测.csv',arm,names,[])
        for name in names:
            edges=[check_edge(e[name,k],False) for k in ['wheels',*AXES]]
            before={v:[check_edge(w[name,k,v],True) for k in WHEELS] for v in ['0.05','0.1','0.2']}
            scores={v:[num(t[name,v][f]) for f in FIELDS] for v in WINDOWS}
            r=m[name,];meta=p[name,]
            check(all(float(r['post_'+f])==v for f,v in zip(FIELDS,scores['post'])),'window')
            check(all(int(r[k])==sum(z['status']==k for z in edges[1:]) for k in STATES),'counts')
            check(edges[0]['real']==num(r['real_ms']) and edges[0]['sim']==num(r['wheel_ms']),'group')
            check(int(meta['corrections'])==0 and len(meta['command_sha'])==64,'inputs')
            result[name]=dict(edges=edges,before=before,values=scores,first=num(r['first_rms']),
                quiet=r['quiet']=='True',command=meta['command_sha'])
    return result


def data(folder):
    root=Path(folder)
    def selected(p):
        return json.loads((p/'冻结.json').read_text(encoding='utf-8'))['selected']
    decay=root/'变速'
    arms=['SR9',selected(root),selected(decay)]
    check(len(set(arms))==3,'candidates')
    rows=[details(p,k) for p,k in zip([root,root,decay],arms)]
    for name in CLIPS:
        for r in rows[1:]:
            check(r[name]['command']==rows[0][name]['command'],'different input')
            for a,b in zip(rows[0][name]['edges'],r[name]['edges']):
                check(a['real']==b['real'] and a['real_status']==b['real_status'],'real observation changed')
    return dict(arms=arms,clips=CLIPS,axes=AXES,rows=rows)


def render(obj):
    payload=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return Path(__file__).with_name('view.html').read_text(encoding='utf-8').replace('@@DATA@@',payload.replace('<',r'\u003c'))


if __name__=='__main__':
    page=render(data(HERE/'校验'))
    out=HERE/'轮速保持.html'
    out.write_text(page,encoding='utf-8')
    print('MATCH page',len(page.encode('utf-8')))
