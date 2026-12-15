"""Synthetic panel audit. Observe actual Guard edges separately from classification."""
import csv,json,sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import __version__ as pil_version
from s2r_initial.panel import Guard
from . import panel
from .panel_audit import sources,history,predict,decode,sha,need

GROUPS=(('dev',470000,12),('held',893000,24))
READABLE=('clean','dim','clutter')
NAMES=('baseline','candidate')


def save(dest,name,data):
    path=dest/(name+'.csv')
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)
    return sha(path)


def encoded(image):
    stream=BytesIO()
    image.save(stream,format='PNG')
    return stream.getvalue()


def offsets(rgb):
    # Independent post-vote check of held-out displacement on the clean enclosure.
    from numpy import asarray,where
    pixels=asarray(rgb)
    y,x=where((pixels==[168,182,185]).all(2))
    return int((x.min()+x.max())//2-96),int((y.min()+y.max())//2-58)


def observe(state,seed,variant,station,held):
    frame=panel.make(state,seed,variant,station,held)
    raw=encoded(frame)
    current=decode(raw)
    need(current is not None and current.info=={} and current.tobytes()==frame.tobytes(),'frame')
    a,b=predict(current)
    rgb=sha256(current.tobytes()).hexdigest()
    return a,b,rgb,sha256(raw).hexdigest(),current


def three(guard_file,labels):
    need(len(labels)==3,'three stations')
    monitor=Guard.start(guard_file)
    n=0
    for i,tag in enumerate(labels):
        t=1000+4000*i
        action='inspect-'+str(i+1)
        if not monitor.observe(t,i,action,tag):
            need(monitor.reason and monitor.current is None,'unlatched')
            break
        need(monitor.consume(t+1400,i,action),'missing consumption')
        n+=1
    need((monitor.reason is None)==(n==3),'unresolved visit')
    events=[json.loads(v) for v in guard_file.read_text().splitlines()]
    need(sum(v['kind']=='consumed' for v in events)==n,'monitor journal')
    return n,monitor.reason or 'all_signed',sha(guard_file)


def matrix(folder,split,base,count):
    held=split=='held'
    rows=[]
    corrupt=[]
    for rep in range(count):
        normal={}
        for station in (1,2,3):
            seed=base+100*rep+station
            normal[station]=observe('normal',seed,'clean',station,held)
            need(normal[station][0:2]==('normal','normal'),'control')
            dx,dy=offsets(normal[station][-1])
            need((9<=abs(dx)<=14 and 6<=abs(dy)<=9) if held else
                 (abs(dx)<=7 and abs(dy)<=4),'displacement')
        for station in (1,2,3):
            seed=base+100*rep+station
            dx,dy=offsets(normal[station][-1])
            for variant in panel.VARIANTS:
                for state in panel.STATES:
                    a,b,digest,file_hash,frame=observe(state,seed,variant,station,held)
                    if variant=='stuck':need(digest==normal[station][2],'not a stale frame')
                    item=dict(split=split,rep=rep,station=station,seed=seed,dx=dx,dy=dy,
                              variant=variant,state=state,readable=int(variant in READABLE),
                              should_sign=int(variant in READABLE and state=='normal'),
                              rgb_sha=digest,png_sha=file_hash,baseline=a,candidate=b)
                    for j,name in enumerate(NAMES):
                        tags=[normal[k][j] for k in (1,2,3)]
                        tags[station-1]=(a,b)[j]
                        n,reason,log=three(folder/(str(len(rows))+'-'+name+'.jsonl'),tags)
                        need(n==(3 if tags[station-1]=='normal' else station-1),'veto position')
                        item.update({name+'_signed':n,name+'_result':reason,name+'_ledger':log})
                    rows.append(item)
                    if variant=='clean':
                        blob=encoded(frame)
                        for issue,bad in [('truncated',blob[:-2]),('crc',blob[:50]+bytes([blob[50]^1])+blob[51:]),
                                          ('tail',blob+b'x')]:
                            tag=panel.classify(decode(bad))
                            need(tag=='unknown','invalid bytes accepted')
                            corrupt.append(dict(split=split,seed=seed,station=station,state=state,
                                  issue=issue,result=tag,sha256=sha256(bad).hexdigest()))
    need(len(rows)==count*3*2*len(panel.VARIANTS),'matrix')
    return rows,corrupt


def summarize(rows):
    result=[]
    for split,_,count in GROUPS:
        for variant in panel.VARIANTS:
            for state in panel.STATES:
                group=[r for r in rows if (r['split'],r['variant'],r['state'])==(split,variant,state)]
                need(len(group)==3*count,'condition')
                for name in NAMES:
                    result.append(dict(split=split,variant=variant,state=state,method=name,n=len(group),
                        normal=sum(v[name]=='normal' for v in group),alarm=sum(v[name]=='alarm' for v in group),
                        unknown=sum(v[name]=='unknown' for v in group),
                        false_sign=sum(v[name]=='normal' and not v['should_sign'] for v in group),
                        false_alarm=sum(v[name]=='alarm' and state=='normal' for v in group),
                        all_signed=sum(v[name+'_signed']==3 for v in group)))
    return result


def main(dest):
    need(not dest.exists(),'new destination')
    src=sources()
    dest.mkdir()
    original=history()
    frozen={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('panel*.py'))}
    hashes={'历史.csv':save(dest,'历史',original)}
    data=[];bad=[];seeds=set();pixels=set()
    for split,base,count in GROUPS:
        with TemporaryDirectory(dir=dest.parent) as tmp:
            rows,invalid=matrix(Path(tmp),split,base,count)
        need(not seeds.intersection(v['seed'] for v in rows),'seed overlap')
        need(not pixels.intersection(v['rgb_sha'] for v in rows),'cross-split duplicate')
        seeds.update(v['seed'] for v in rows)
        pixels.update(v['rgb_sha'] for v in rows)
        if split=='dev':src['development_sha']=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        need(frozen=={p.name:sha(p) for p in Path(__file__).parent.glob('panel*.py')},'method changed')
        data.extend(rows)
        bad.extend(invalid)
        print(split,len(rows),len(invalid),flush=True)
    hashes['观测.csv']=save(dest,'观测',data)
    hashes['损坏.csv']=save(dest,'损坏',bad)
    prior=dict(rows=len(original),rgb=len({r['rgb_sha'] for r in original}),
               original_alarm=sum(r['unapplied_label']=='alarm' for r in original),
               baseline_normal=sum(r['baseline']=='normal' for r in original),
               candidate_normal=sum(r['candidate']=='normal' for r in original))
    meta=dict(inputs=src,frozen=frozen,history=prior,rows=len(data),seeds=len(seeds),images=len(pixels),
              damaged=len(bad),methods=NAMES,stations=3,groups=summarize(data),hashes=hashes,
              guard_runs=len(data)*2,pillow=pil_version,device=False,training=False)
    with (dest/'统计.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
        f.write('\n')

if __name__=='__main__':main(Path(sys.argv[1]))
