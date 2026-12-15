"""Synthetic first-station jobs on one serialized timeline. No motion backend."""
from concurrent.futures import ProcessPoolExecutor
import json
from s2r_mapshift.epoch_physical import review_one
from s2r_mapshift.source import HERE
from .frame_chain import Packet,Channel,review
from .frame_delay import M,require,read,sha

CASES=('measured','zero_yaw','timing','lag100','lag101','link200','link201','late_image',
       'loss','frame_loss','outage','imu','bias_plus','bias_minus','disagree','follow_loss','follow_4200')
STABLE=('shown','hidden','report_late','shared_bias','watermark')

def schedule(rows,k,first,case):
    """Assign each packet's last dependency arrival. Omit incomplete observations."""
    require(case in CASES+STABLE,'case')
    anchor=rows[k]
    zero=max(anchor['rear_imu_ns'],anchor['front_imu_ns'])
    stream=[]
    for i in range(k-24,k+65):
        x=rows[i]
        raw=case in ('measured','zero_yaw')
        step=x['rear_seq']-anchor['rear_seq'] if raw else i-k
        if not -24<=step<=64:continue
        require(x['rear_seq']==x['front_seq'],'pair')
        t=step*100
        stamp=first+t
        base=first*M-zero if raw else stamp*M-max(x['rear_imu_ns'],x['front_imu_ns'])
        arrivals=[base+x[key] for key in ('rear_host_ns','front_host_ns','rear_imu_ns','front_imu_ns')]
        rear,front=(float(x['rear_deg']),float(x['front_deg'])) if case=='measured' else (0.,0.)
        if case=='late_image' and t==100:arrivals[0]+=40*M
        if case=='outage' and t>=300:arrivals[1]=None
        if case=='imu' and t>=300:arrivals[2]=None
        if case=='frame_loss' and 100<=t<=1100:arrivals[0]=None
        if None in arrivals:continue
        if ((case=='loss' and t==100) or (case=='follow_4200' and t>=4200)
                or (case=='follow_loss' and t>=600)):continue
        if t>=200:
            if case=='bias_plus':rear=front=1.51
            if case=='bias_minus':rear=front=-1.51
            if case=='disagree':rear=.61
        stream.append(Packet(stamp,max(arrivals),rear,front))
    return stream

def trial(rows,k,doc,grant,mode,case):
    start=doc['boards'][0]['start']
    stream=schedule(rows,k,start,case)
    changes=[e[0] for e in doc['changes']]
    if case=='shown':changes.append(start+560)
    if case=='report_late':changes.append(start+620)
    end=start+300 if mode=='stale' else None
    if case=='watermark':end=start+540
    c=Channel(start-2400,stream,changes,end)
    old=doc['events'][0]['job']
    lag={'lag100':100,'lag101':101}.get(case,50)
    link={'link200':200,'link201':201}.get(case,50)
    records=[]
    for j,row in enumerate(doc['boards']):
        s=row['start']
        out,slot=review(old,s,row['captures'],None,None,None,lag,link,channel=c)
        require(c.now==row['ms'],'end time')
        # Oracle strictly for scoring. No unreported change is passed to review().
        invalid=case in STABLE
        wrong=out['decision']!='hold' and (invalid or out['decision']!=row['decision'])
        records.append(dict(round=j,start=s,reference=row['decision'],**out,
                            false_go=int(wrong),mismatch=int(out['decision']!=row['decision'])))
    mismatch=sum(r['mismatch'] for r in records)
    accepted=0
    if not mismatch and grant>=0:
        chain=[e for e in doc['events'] if row['ms']<=e['ms']<=grant]
        require(chain[-1]['status']=='ACCEPTED','receipt')
        accepted=c.follow(slot,chain)
    useful=[r for r in records if r['decision']!='hold']
    late=next((r['start']-start for r in useful),-1)
    # History after divergence is a replay probe, not a new trajectory.
    absent=max(0,1+(c.now-start-300)//100)
    return dict(missing_imu=absent if case=='imu' else 0,
                missing_images=absent if case=='outage' else int(case=='frame_loss'),
                eligible=int(grant>=0),grant=accepted,mismatch=mismatch,
                false_go=sum(r['false_go'] for r in records),false_grant=accepted*int(invalid),
                first_use_ms=late,retries=sum(r['round']>0 for r in records if late<0 or r['start']-start<=late),
                last_ms=c.now-start),records

def job(args):
    i,ref,rows=args
    site,mode=ref['site'],ref['mode']
    folder=HERE/'实跑'/f'{site}_{mode}'
    receipt,rounds=review_one(folder)
    require({k:str(v) for k,v in receipt.items()}==ref,'receipt mismatch')
    doc=json.loads((folder/'log.json').read_text())
    require(len(rounds)==len(doc['boards']),'rounds')
    k=24+((i*83)%(len(rows)-88))
    jobs=[]
    reviews=[]
    for case in CASES+(STABLE if mode=='stable' else ()):
        result,steps=trial(rows,k,doc,receipt['next_grant'],mode,case)
        keys=dict(site=site,mode=mode,case=case,anchor=k)
        jobs.append(dict(**keys,**result,log_sha=ref['log_sha']))
        reviews.extend(dict(**keys,**r) for r in steps)
    return jobs,reviews

def matrix(rows):
    path=HERE.parent/'epoch/正式/五类物理工单.csv'
    require(sha(path)=='94a83c17582669c227a63f607ab0403723d5fa0d8b378da83b940805812431c3','panel pin')
    refs=read(path)
    require(len(refs)==len({(x['site'],x['mode']) for x in refs})==150,'jobs')
    with ProcessPoolExecutor(4) as pool:
        values=list(pool.map(job,[(i,ref,rows) for i,ref in enumerate(refs)]))
    jobs=[r for x in values for r in x[0]]
    reviews=[r for x in values for r in x[1]]
    stats=[]
    for case in CASES+STABLE:
        group=[x for x in jobs if x['case']==case]
        steps=[x for x in reviews if x['case']==case]
        agg=lambda rows,k:sum(r[k] for r in rows)
        require(len(steps)==(30 if case in STABLE else 510),'coverage')
        stats.append(dict(case=case,jobs=len(group),rounds=len(steps),holds=sum(x['decision']=='hold' for x in steps),
            mismatch=agg(group,'mismatch'),false_go=agg(group,'false_go'),grant=agg(group,'grant'),
            false_grant=agg(group,'false_grant'),eligible=agg(group,'eligible'),valid_rounds=agg(steps,'local'),
            complete=sum(r['frames']==3 for r in steps),frames=agg(steps,'frames'),early100=agg(steps,'early100'),
            extra_ms=sum(max(0,r['extra_ms']) for r in steps),retries=agg(group,'retries'),
            recovered=sum(r['first_use_ms']>0 for r in group),
            wait_ms=sum(max(0,r['first_use_ms']) for r in group),peak_ms=max(r['longest_ms'] for r in steps)))
    return jobs,reviews,stats
