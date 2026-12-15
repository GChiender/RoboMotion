"""Re-associate frozen boxes from metadata. Never supply a previous label to the tracker."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import sys,json,gzip
from s2r_jointloop import camera_run as camera
from .history_score import HERE,PRIOR,OLD,read,require,sha,save,check_meta
from .history_records import offset,parse
from .history_delta import digest
from .history_control import audit

ROOT=camera.f.LAB/'P30W_仿真训练'/camera.f.TAG/'视觉/本台图像时序01/gpu.jsonl'
GPU='c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616'
ASSOC='5e63bc7b89e0342fe4e06d20bd37c6efacd23c88ab955229c2d65b2c34a3ba8f'
IDEA='708ee56a0be5bca640e7d9c5deeda1e665ad0a3c88bed9958e3b915edd5fbd76'
SIDES=('0','2')
V=camera.f.V.parent

def source():
    camera.offline()
    require(sha(ROOT)==GPU and sha(HERE/'identity.md')==IDEA,'hypothesis or labels')
    camera.f.verified()
    sys.path.insert(0,str(V/'v8'))
    import route,logic,core8,score
    for mod,expected in [(route,ASSOC),(logic,'e3d71776d362de6086910eaffa89ce4d52f75fa6b2b53b4699aa6d87a4e232b6'),
         (core8,'66c1ee41dc770d150b9f04272173572b638f026e6fad07de6848c8b690ef3fad'),
         (score,'a01147dbd4b0fefc392ecf492eba266ac825f67516416036ffeb74229720fae9')]:
        require(sha(Path(mod.__file__))==expected,'tracker dependency')
    labels=[json.loads(line) for line in ROOT.read_text().splitlines()]
    pairs,_=camera.batches()
    require(len(pairs)==len(labels)==5301,'source frame count')
    for j,(pair,r) in enumerate(zip(pairs,labels,strict=True)):
        require(r['seq']==j,'source order')
        for m,v in zip(pair,r['views'],strict=True):
            path=camera.f.SOURCE/'同步影像'/m['camera']/('%07d.mjpg'%m['segment'])
            with path.open('rb') as f:
                f.seek(m['offset_bytes'])
                image=f.read(m['length_bytes'])
            require(m['camera']==v['camera'] and m['sequence']==j and v['sha256']==sha256(image).hexdigest(),'JPEG order')
    return route,pairs,labels

def replay(rows,db,route,pairs,labels):
    full=route.Tracks()
    reset=route.Tracks()
    segments=[];states=[]
    prev=None
    for i,r in enumerate(rows):
        j=int(r['seq'])
        require(j==(4465+i)%5301 and int(r['index'])==i-8 and int(r['order'])==i,'replay order')
        if i==0 or j==0:
            reset=route.Tracks()
            segments.append(dict(epoch=len(segments),start=i-1,first=j,last=j,end=i-1,pairs=0,seed=full.uid,
                            new0=0,new2=0,boxes0=0,boxes2=0,cuts0=0,cuts2=0,final=full.uid))
        seg=segments[-1]
        seg.update(last=j,end=i-1,pairs=seg['pairs']+1)
        state=dict(epoch=seg['epoch'],start=seg['seed'])
        for k,m,v in zip(SIDES,pairs[j],labels[j]['views'],strict=True):
            ego,decision=db[r['detail'+k]]
            # Recreate each original delivery digest. The first pair has a cold Ego estimator.
            official=dict(v,full=camera.f.anonymous(decision),ego_valid=bool(ego['valid']))
            require(digest(official)==r['terminal'+k],'terminal reconstruction')
            require(official==dict(v,ego_valid=False) if i==0 else official==v,'source decision changed')
            require(str(int(official['first']['alarm']))==r['first'+k+'_alarm'] and
                    str(int(official['full']['alarm']))==r['full'+k+'_alarm'],'alarm bit')
            meta=dict(m,fallback=v['fallback'])
            continuity=route.follows(full.last.get(meta['camera']),meta)
            require(not continuity or j!=0,'source wrap')
            people=decision['people']
            boxes=[dict(bbox_xyxy=row['bbox_xyxy']) for row in people]
            before=full.uid
            actual=full.process(meta,boxes)
            fresh=reset.process(meta,boxes)
            require(len(actual)==len(people)==len(fresh),'association size')
            for p,q,u in zip(actual,people,fresh,strict=True):
                require(p['track_id']==q['track_id']==u['track_id']+seg['seed'] and
                    p['trail']==q['trail']==u['trail'],'association mismatch')
            require(full.uid==seg['seed']+reset.uid,'counter')
            state['uid'+k]=full.uid
            seg['new'+k]+=full.uid-before
            seg['boxes'+k]+=len(people)
            seg['cuts'+k]+=int(not continuity)
        seg['final']=full.uid
        states.append(state)
    require([s['pairs'] for s in segments]==[836,5301,5301,2026],'input cycles')
    return states,segments

def comparisons(rows,states,db):
    legacy=read(PRIOR/'循环/同图.csv')
    require(len(legacy)==8155,'prior pair count')
    fields=defaultdict(Counter);checks=[];counts=Counter()
    for scheme,start in [('legacy',5309),('whole',6137)]:
        for i in range(start,len(rows)):
            a=rows[i]
            j=int(a['seq'])
            segment='suffix' if i>=8082 else 'prefix'
            ref=8+(i-8)%5301 if scheme=='legacy' else 836+j
            if scheme=='whole':segment='second' if i<11438 else 'partial'
            b=rows[ref]
            require(a['seq']==b['seq'] and ref<i,'identity')
            if scheme=='legacy':
                prior=legacy[i-5309]
                require(int(prior['seq'])==i-1 and int(prior['reference'])==ref-1 and prior['segment']==segment and
                        prior['jpeg']==a['seq'],'legacy binding')
            for k in SIDES:
                if scheme=='legacy':
                    new,old=[states[n]['uid'+k] for n in (i,ref)]
                else:
                    new=states[i]['uid'+k]
                    old=new-(states[i]['start']-states[ref]['start'])
                    require(states[ref]['uid'+k]==old,'full-cycle seed counter')
                x=a['detail'+k];y=b['detail'+k]
                v=offset(db[x],db[y],new,old)
                require(v['exact']==(x==y),'raw digest')
                key=(scheme,segment,'video'+k)
                if scheme=='legacy':require(int(prior['detail'+k])==int(not v['exact']),'prior difference')
                fields[key].update(v['fields'])
                item=dict(method=scheme,section=segment,camera='video'+k,seq=i-1,reference=ref-1,jpeg=j,
                          epoch=states[i]['epoch'],ref_epoch=states[ref]['epoch'],people=v['n'],shift=v['shift'],
                          different=int(not v['exact']),after=int(not v['after']),posthoc=int(not v['posthoc']),changed_fields=sum(v['fields'].values()))
                checks.append(item)
                counts[key,v['shift']]+=1
    totals=[];detail=[];by_shift=[]
    for key,paths in fields.items():
        scheme,segment,cam=key
        sub=[r for r in checks if (r['method'],r['section'],r['camera'])==key]
        labels=dict(method=scheme,section=segment,camera=cam)
        totals.append(dict(**labels,frames=len(sub),nonempty=sum(r['people']>0 for r in sub),people=sum(r['people'] for r in sub),
                    different=sum(r['different'] for r in sub),after=sum(r['after'] for r in sub),
                    posthoc=sum(r['posthoc'] for r in sub),discordant=sum((r['people']>0)!=bool(r['different']) for r in sub),changes=sum(paths.values())))
        for name,count in sorted(paths.items()):detail.append(dict(**labels,field=name,count=count))
        for (which,shift),num in sorted(counts.items()):
            if which==key:by_shift.append(dict(**labels,shift=shift,frames=num))
    return checks,totals,detail,by_shift

def run(src,out):
    meta=check_meta(src)
    route,pairs,labels=source()
    records=read(src/'整场.csv')
    previous=read(OLD/'整场.csv')
    require(len(records)==len(previous)==13464 and all(
       all(r[k]==p[k] for k in ('seq','order','terminal0','terminal2','detail0','detail2'))
       for r,p in zip(records,previous,strict=True)),'same-history prerequisite not met')
    expect={r['detail'+k] for r in records for k in SIDES}
    with gzip.open(src/'内部.jsonl.gz','rt',encoding='utf-8') as f:raw=parse(f,expect)
    states,segments=replay(records,raw,route,pairs,labels)
    checks,totals,fields,counts=comparisons(records,states,raw)
    print('segments',segments)
    save(out/"异序双路.csv",audit(checks,segments))
    print('raw',len(raw),'comparisons',totals,'fields',fields)
    for name,data in [('逐帧',checks),('重关联',segments),('摘要',totals),('字段',fields),('偏移',counts)]:
        save(out/(name+'.csv'),data)
    note=dict(clock=meta['input_sha'],manifest=meta['manifest'],association=ASSOC,base=meta['base'],views=GPU,
              hypothesis=IDEA,observed=len(records)*2,unique_details=len(raw),identical_history=True,offline=True,weights_changed=False,
              source_files={f:sha(src/f) for f in ('环境.json','整场.csv','资源.csv','内部.jsonl.gz')})
    with (out/'复核.json').open('x') as f:json.dump(note,f,indent=2,ensure_ascii=False)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
