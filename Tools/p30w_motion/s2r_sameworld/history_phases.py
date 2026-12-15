"""Decompose CPU-visible timing intervals for alarm-producing pairs."""
from pathlib import Path
import sys
from .history_score import OLD,PRIOR,read,require,save

def parts(r):
    t=lambda k:int(r[k+'_ns'])
    alarms=[t('initial'+k) for k in ('0','2') if int(r['first'+k+'_alarm'])]
    if not alarms:return None
    marks=[t('due'),max(t('rear_due'),t('front_due')),t('decoded'),t('resume'),t('primary'),min(alarms),t('finish')]
    if sorted(marks)!=marks:raise ValueError('inconsistent timing')
    return dict(sum=marks[-2]-marks[0],**dict(zip(['source','prep','wait','primary','lane','rest'],
                [b-a for a,b in zip(marks,marks[1:])],strict=True)))

def paired_stages(arms):
    def resolved(r):
        v=parts(r)
        if v:
            require(v['sum']+v['rest']==int(r['due_latency_ns']),'alarm accounting')
            v['crop']=int(r['crops'])
            v['before']=int(bool(r.get('released_ns')) and int(r['crops'])>0 and
                            int(r['released_ns'])<v['sum']+int(r['due_ns']))
        return v
    found=[]
    for a,b in zip(*arms,strict=True):
        require(all(a[k]==b[k] for k in ('seq','order','index','first0_alarm','first2_alarm','crops',
                'due_ns','rear_due_ns','front_due_ns','detail0','detail2','terminal0','terminal2')),'cannot pair stages')
        x,y=resolved(a),resolved(b)
        if x:found.append((x,y))
    return found

def stats(tag,region,pairs):
    from s2r_isolation.score import pct
    for group in ('all','none','crops'):
        filtered=[p for p in pairs if group=='all' or (p[1]['crop']>0)==(group=='crops')]
        if not filtered:continue
        for j,arm in enumerate(('base','early')):
            v=[p[j] for p in filtered]
            means={k+'_ms':round(sum(r[k] for r in v)/len(v)/1e6,6) for k in
                  ('source','prep','wait','primary','lane','sum','rest')}
            yield dict(tape=tag,section=region,scope=group,arm=arm,n=len(v),released_before=sum(r['before'] for r in v),
                first_p95_ms=round(pct([r['sum'] for r in v],95)/1e6,6),**means)

def run(src,out):
    from s2r_continuum.core import PARENT
    from s2r_isolation.trace import resource
    report=[];loads=[]
    for name,dirs in [('long',[src,OLD]),('short',[PARENT/'实测',PRIOR/'实测'])]:
        arms=[]
        for k,d in zip(('base','early'),dirs):
            rows=read(d/'整场.csv')
            window=dict(start=int(rows[0]['origin'])+int(rows[0]['submit_ns']),
                        end=int(rows[-1]['origin'])+int(rows[-1]['finish_ns']))
            loads.append(dict(tape=name,arm=k,n=len(rows)-8,**resource(window,read(d/'资源.csv'))))
            arms.append(rows[8:])
        regions=[('all',arms)] if name=='short' else [
            ('all',arms),('prefix',[a[:8074] for a in arms]),('suffix',[a[8074:] for a in arms])]
        for region,observations in regions:
            report.extend(stats(name,region,paired_stages(observations)))
    save(out/'首报分解.csv',report)
    save(out/'资源背景.csv',loads)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
