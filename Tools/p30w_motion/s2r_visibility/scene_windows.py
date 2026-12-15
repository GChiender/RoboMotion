"""Link both archived camera streams to V10 decisions and inspect label-level continuity."""
from pathlib import Path
import json,csv,sys
from collections import Counter
from s2r_recovery.alarm_sample import ROOT,read,require,digest,VISION
from s2r_recovery.alarm_review import FILES,save
from .scene_core import silent,reason_mask
from .scene_replay import D,HASH

CLOCK=ROOT/'clock/frames.jsonl'
SOURCES={
    CLOCK:'591b1433a8777aa35f390d426023607637fc6424ce29d0624adb7ccfec70e5cf',
    D/'frames.jsonl':'78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6',
    D/'full.jsonl':'d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca',
    ROOT/'replay/gpu.jsonl':FILES[ROOT/'replay/gpu.jsonl'],
    ROOT/'delivery/full.jsonl':FILES[ROOT/'delivery/full.jsonl'],**HASH}
SECTIONS={'C':(11099,17498),'D':(0,5300),'Dpre':(0,4472),'Dmain':(4473,5048),
    'Dpost':(5049,5300),'reference':(4572,4625),'D1':(4630,4796),'D2':(4803,5043),'rotate_span':(4572,5031)}

def dump(p,a):
    with p.open('x') as f:json.dump(a,f,ensure_ascii=False,indent=2,allow_nan=False)
def records(tag):
    shifts=(11099 if tag=='C' else 0)
    cam=ROOT/'replay' if shifts else D
    full=read((ROOT/'delivery' if shifts else D)/'full.jsonl')
    rows=read(cam/'gpu.jsonl')
    frames=read(CLOCK if shifts else D/'frames.jsonl')
    require(len(full)==len(rows)==len(frames)//2==(6400 if shifts else 5301),'coverage')
    pairs=[]
    for i,(p,r,a,b) in enumerate(zip(rows,full,frames[::2],frames[1::2],strict=True)):
        require(i+shifts==p['seq']==r.get('source_seq',r['seq']) and a['seq']==b['seq']==i,'gaps')
        entry=dict(session=tag,seq=p['seq'],t0=a['board_ns'],t2=b['board_ns'],first=0,full=0,
                   valid=int(not r['invalid'] and r['strict_links']),issues='|'.join(r['invalid']))
        for f,v,j,q in zip((a,b),p['views'],('0','2'),r['views'],strict=True):
            require(v['camera']==f['camera']==q['camera']=='video'+j and v['sha256']==f['sha256']==q['sha256'],'identity')
            for level in ('first','full'):
                bits=reason_mask(v[level])
                entry[level+j]=bits
                entry[level]|=bits
            for name in ('sha256','segment','idx'):
                entry[name+j]=f[name]
        require(bool(entry['full'])==r['alarm'] and bool(entry['full']&6)==r['people_risk'],'lost flag')
        pairs.append(entry)
    return pairs

def spans(raw):
    out=[];summary=[]
    for group,(lo,hi) in SECTIONS.items():
        rows=[r for r in raw['C' if group=='C' else 'D'] if lo<=r['seq']<=hi]
        require(len(rows)==hi-lo+1,'slice')
        for stage,mask in [('terminal',-1),('both',-1),('scene_only',1),('person_only',6),('valid_both',-1)]:
            view=[]
            for r in rows:
                atom=dict(r)
                atom.update(first=r['first']&mask,full=r['full']&mask)
                if stage=='terminal':atom['first']=0
                if stage=='valid_both' and not atom['valid']:atom['full']|=16
                view.append(atom)
            for gap in [250,150]:
                runs=silent(view,gap=gap)
                quiet=sum(not (r['first']|r['full']) for r in view)
                require(sum(b-a+1 for a,b,_ in runs)==quiet,'coverage')
                cfg=dict(period=group,branch=stage,gap_ms=gap)
                summary.append(dict(**cfg,n=len(rows),quiet=quiet,intervals=len(runs),ge2=sum(dt>=2000 for _,_,dt in runs),
                   longest_ms=max((dt for _,_,dt in runs),default=None)))
                for a,b,dt in runs:
                    out.append(dict(**cfg,start=a,end=b,samples=b-a+1,span_ms=dt,ge2=int(dt>=2000)))
    return out,summary

def run(out):
    for p,h in SOURCES.items():require(digest(p)==h,p.name)
    pairs={tag:records(tag) for tag in 'CD'}
    runs,summary=spans(pairs)
    groups=[];hard=[]
    for group,(lo,hi) in SECTIONS.items():
        rows=[r for r in pairs['C' if group=='C' else 'D'] if lo<=r['seq']<=hi]
        for stage in ('first','full','both'):
            count=Counter()
            for r in rows:
                bits=r['first']|r['full'] if stage=='both' else r[stage]
                count[bits]+=1
            groups.append(dict(period=group,branch=stage,n=len(rows),silent=count[0],scene=count[1],
                human=sum(count[i] for i in (2,4,6)),together=sum(count[i] for i in (3,5,7)),old=count[8],
                prior_with_person=sum(count[i] for i in range(9,16))))
            require(sum(list(groups[-1].values())[3:])==len(rows),'accounting')
    for row in pairs['D']:
        for j in ('0','2'):
            if row['full'+j]&8:
                hard.append(dict(seq=row['seq'],camera='video'+j,first=row['first'+j],full=row['full'+j],start=row['seq']-3,
                    end=row['seq']+3,sha256=row['sha256'+j]))
    save(out/'原始双视.csv',pairs['C']+pairs['D'])
    save(out/'双视汇总.csv',groups)
    save(out/'无提示窗口.csv',runs)
    save(out/'窗口汇总.csv',summary)
    save(out/'保留告警.csv',hard)
    dump(out/'原始散列.json',{str(p.relative_to(VISION)):h for p,h in SOURCES.items()})
    print('retained',len(hard),flush=True)
    print([r for r in summary if r['gap_ms']==250 and r['period'] in ('Dmain','D2','rotate_span')])
if __name__=='__main__':run(Path(sys.argv[1]))
