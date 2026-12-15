"""Independent contact *simulation*. No controller receives ground truth or an image-derived contact."""
import sys,csv,json,hashlib
from pathlib import Path
from dataclasses import replace
from collections import Counter
from s2r_earlystop import panel as images
from .panel import Review,Contact
from .panel_data import cases,rows,HELD,PINS,ROOT,require,sha

# Fixed fault schedule. The simulator reads only this event schedule and the ticket.
FAULT={'W101':1,'W105':2,'W109':2,'W113':2,'W117':1,'W121':2,'W125':2,'W129':2}
ATTACK=('missing','one','old','copy','wrong_station','trip','conflict','late','reverse','lost','error','retag','replace','visual_only')

def arm(mode):
    def begin(t):
        def poll(now):
            source=f'{t.site}/{t.station}/contact'
            def sample(i,dt):
                return Contact(t,source,i,t.issued_ms+dt,t.issued_ms+dt+20,True,False)
            a,b=sample(1,1100),sample(2,1300)
            if mode=='missing':return None
            if mode=='one':return (a,)
            if mode=='old':return sample(1,999),sample(2,1199)
            if mode=='copy':return a,replace(b,ticket=replace(t))
            if mode=='wrong_station':return a,replace(b,source=f'{t.site}/{t.station%3+1}/contact')
            if mode=='trip':return a,replace(b,running=False,tripped=True)
            if mode=='conflict':return replace(a,tripped=True),b
            if mode=='late':return a,replace(b,receive_ms=now+1)
            if mode=='reverse':return b,a
            if mode=='lost':return a,replace(b,sequence=3)
            if mode=='error':raise TimeoutError
            require(mode in ('ok','retag','replace','visual_only'),'mode')
            return a,b
        return poll
    return begin

def check(site,shots,passed,mode,target):
    def start(t):
        return arm(mode if t.station==target else 'ok')(t)
    review=Review(site,None if mode=='unavailable' else start)
    n=0
    for r in shots:
        im=r.image
        if not review.observe(r.seen,r.station,r.action,im):break
        if r.used is None:break
        active=r.station==target
        if active and mode=='replace':im=images.make('normal',205142)
        action=r.action+':stale' if active and mode=='retag' else r.action
        if not review.consume(r.used,r.station,action,im,not(active and mode=='visual_only')):break
        n+=1
    result=review.finish(passed)
    return dict(state=result,signed=n,reason=review.reason or 'matched')

def write(p,ls):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(ls[0]))
        out.writeheader();out.writerows(ls)

def held():
    # Reuse all held suspect snapshots pairwise. Deliberately same pixels and
    # the same optical input even though the simulated process state changes.
    pairs={}
    for row in rows(HELD):
        if row['split']=='held' and row['variant']=='stuck':
            require(row['candidate_result']=='all_signed','old vote')
            im=images.make(row['state'],int(row['seed']),'stuck',int(row['station']),True)
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            require(digest==row['rgb_sha'],'RGB')
            pairs.setdefault(row['seed'],{})[row['state']]=(digest,im,int(row['station']))
    require(len(pairs)==72,'held')
    out=[]
    for seed,pair in pairs.items():
        a,im,i=pair['alarm']
        require(pair['normal'][0]==a,'same pixels')
        # Use the held picture at its original station. Generate other stations separately.
        result={}
        for mode in ('ok','trip','unavailable'):
            def begin(t):return arm(mode if t.station==i else 'ok')(t)
            review=Review('H'+seed,None if mode=='unavailable' else begin)
            for j in (1,2,3):
                frame=im if i==j else images.make('normal',int(seed)+110000+j)
                if not (review.observe(j*3000,j,str(j),frame) and review.consume(j*3000+1400,j,str(j),frame,True)):break
            result[mode]=int(review.finish(True)=='EVIDENCE_MATCH')
        require(result==dict(ok=1,trip=0,unavailable=0),'held pair')
        out.append(dict(seed=seed,station=i,rgb=a,**result))
    return out

def main(base):
    report=[];matrix=Counter();original=[];alerts=[]
    for g,r,shots,votes in cases():
        site=r['site'];w=g=='面板'
        original.extend(dict(scene=g,**v,used=s.used) for s,v in zip(shots,votes,strict=True))
        target=FAULT.get(site,0)
        if w:
            suspect=votes[target-1]
            require(suspect['truth']=='alarm','fixture')
            if suspect['accepted']:alerts.append(site)
        passed=r.get('qualified',r['complete'])=='1'
        for mode in (('trip','unavailable','ok') if w else ('unavailable','ok')):
            res=check(site,shots,passed,mode,target)
            report.append(dict(scene=g,site=site,mode=mode,observed=len(votes),prior_signed=sum(v['accepted'] for v in votes),
                       complete=r['complete'],prior_qualified=r.get('qualified',''),**res))
            if mode=='unavailable':require(res['signed']==0 and res['state']=='REVIEW','missing second source')
            if mode=='trip':require(res['signed']==target-1 and res['state']=='REVIEW','independent veto')
            if mode=='ok':require((res['state']=='EVIDENCE_MATCH')==passed,'prior outcome')
        if not w and passed:
            for i in (1,2,3):
                for mode in ATTACK:
                    res=check(site,shots,True,mode,i)
                    require(res['signed']==i-1 and res['state']=='REVIEW','bad receipt')
                    matrix[g,i,mode,res['reason']]+=1
    require(set(alerts)=={'W109','W125'} and len(original)==301,'baseline')
    extra=held()
    base.mkdir()
    detail=[dict(scene=g,station=i,mode=mode,reason=reason,review=count) for (g,i,mode,reason),count in sorted(matrix.items())]
    write(base/'逐站.csv',original)
    write(base/'任务.csv',report)
    write(base/'故障.csv',detail)
    write(base/'同图.csv',extra)
    stats=dict(device=False,temporal_policy='simulation_only',real_contact_samples=0,held_pairs=len(extra),prior_false=alerts,
        held_rgb_unique=len({r['rgb'] for r in extra}),same_failure_unresolved=sum(r['ok'] for r in extra),
        panels=len(original),unique_pixels=len({v['pixels'] for v in original}),
        cases=len(report),injected=sum(matrix.values()),reviewed=sum(matrix.values()),normal_matched=sum(
          r['mode']=='ok' and r['scene']!='面板' and r['state']=='EVIDENCE_MATCH' for r in report),
        pins={str(p.relative_to(ROOT)):v for p,v in PINS.items()},
        files={f.name:sha(f) for f in sorted(base.glob('*.csv'))})
    require(stats['normal_matched']==93 and stats['injected']==93*3*len(ATTACK),'matrix')
    with (base/'摘要.json').open('x') as f:json.dump(stats,f,indent=2,ensure_ascii=False)
    print('MATCH panel',len(original),len(report),sum(matrix.values()),len(extra))

if __name__=='__main__':main(Path(sys.argv[1]))
