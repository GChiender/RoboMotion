"""Measure both D cameras together, with IMU and offline counterfactual holds."""
import csv,json,sys
from pathlib import Path
import numpy as np
from s2r_rgb.inputs import OLD, LIVE_RECORD
from s2r_newaisle.texture import hints
from .twins import MS, intersect, runs, gyro, delayed, persistent, event, nearest, require
from .twins_source import acquire,digest,CAM

FORMATS=[
    ('6e325025284d4bafcd4b93466cd16b3441a4698cd62a2c32597e8f0671c8b61b','f94e8f1937544377acf3af2998453221340d97cbb631a8b599681e3ab5ac5879'),
    ('d085afabea17d13633b4f12db226af4d77d53cedb717b22884c6d11b88b1202c','c9589489d5bf0f449569ebcfbc12c5be0c25a971711cbc53c38d0e9798a56b09')]


def write(dest,name,rows):
    with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def stats(arr):
    q=('min','p05','p50','p95','p99','max')
    return dict(zip(q,np.round(np.percentile(arr,[0,5,50,95,99,100]),6) if len(arr) else [None]*6))


def ports(pair):
    for root,hashes in zip((OLD,LIVE_RECORD),FORMATS):
        for n,cam in enumerate(CAM):
            p=root/'同步影像'/cam/'events.jsonl'
            require(digest(p)==hashes[n],'format drift')
            with p.open() as f: h=json.loads(next(f))
            require(h['event']=='format' and h['node']==cam and h['epoch']==1 and
                    f'/1-1.{n+3}/' in h['sysfs'] and h['fps_num']==10 and h['fps_den']==1,'device')
            if root==LIVE_RECORD:
                require(h['boot_id']==pair[n][0]['boot'],'format boot')


def values(rr,key):
    return [f[key] for f in rr]


def skew(dest,pair,turns):
    rear,front=pair
    a,b=(values(x,'driver') for x in pair)
    ab,ba=nearest(a,b),nearest(b,a)
    timeline=[]
    for i,j in enumerate(ab):
        require(ba[j]==i and i==j==rear[i]['seq']==front[j]['seq'],'mutual coverage')
        r,f=rear[i],front[j]
        timeline.append(dict(seq=i,front_v4l2_ns=b[j],rear_minus_front_us=(a[i]-b[j])//1000,
                             front_window=event(f['stamp'],turns),rear_window=event(r['stamp'],turns),
                             dq_delta_us=(r['dq']-f['dq'])/1000,rx_delta_us=(r['rx']-f['rx'])/1000,
                             rear_vote=r['vote'],front_vote=f['vote']))
    write(dest,'近邻序列',timeline)
    out=[]
    for window in ['full','turns']+[v[0] for v in turns]:
        group=[x for x in timeline if window=='full' or
               x['front_window']==x['rear_window'] and (x['front_window']==window or
               window=='turns' and x['front_window']!='outside')]
        for key in ('rear_minus_front_us','dq_delta_us','rx_delta_us'):
            data=np.array(values(group,key))/1000
            out.append(dict(window=window,delta_ms=key[:-3],pairs=len(data),rear_earlier=int((data<0).sum()),
                            **stats(data),abs_err_vs_minus4_ms=round(float(np.median(abs(data+4))),6) if key.startswith('rear') else None))
    write(dest,'方向时差',out)


def support(dest,pair,turns):
    summary=[]
    segments=[]
    cut=[(a,b) for _,a,b in turns]
    def report(name,clock,streams,period):
        for side,spans in zip((*CAM,'both'),[*streams,intersect(*streams)]):
            lengths=[(hi-lo)/MS for lo,hi in spans]
            summary.append(dict(period=period,clock=clock,kind=name,camera=side,n=len(spans),
                                sum_ms=round(sum(lengths),6),longest_ms=max(lengths,default=0)))
            if period=='full':
                for lo,hi in spans:
                    segments.append(dict(camera=side,clock=clock,kind=name,start_ns=lo,end_ns=hi,
                                         length_ms=(hi-lo)/MS,turn_ms=round(sum((b-a)/MS for a,b in
                                         intersect([(lo,hi)],cut)),6) if clock=='stamp' else None))
    for k in ('stamp','driver','dq','rx'):
        for limit in (120,150,250):
            for p in (0,1):
                spans=[delayed(values(rows[p:],k),limit*MS) for rows in pair]
                report('age_gt_'+str(limit),k,spans,'active' if p else 'full')
                if k=='stamp' and not p:report('age_gt_'+str(limit),k,[intersect(x,cut) for x in spans],'turns')
    for k in ('stamp','dq','rx'):
        for name,fn in [('unknown',lambda r:r['vote']==2),('frozen',lambda r:r['frozen']),
                        ('identical',lambda r:r.get('identical',False)),('strip',lambda r:r['strip'])]:
            spans=[runs(values(rr,k),list(map(fn,rr)),150*MS) for rr in pair]
            report(name,k,spans,'full')
            if k=='stamp':report(name,k,[intersect(x,cut) for x in spans],'turns')
    write(dest,'同窗',summary)
    write(dest,'时段',segments)


def transitions(dest,pair,t,y,turns):
    metrics=[]
    motion=[]
    details=[]
    failures=[]
    for cam,rows in zip(CAM,pair):
        for prev,r in zip(rows,rows[1:]):
            r['window']=event(r['stamp'],turns)
            r['dt']={k:(r[k]-prev[k])/MS for k in ('driver','dq','rx')}
            r['dt']['buffer']=(r['dq']-r['driver'])/MS
            r['repeat']=prev['jpeg']==r['jpeg']
            r['reduced']=prev['rgb']==r['rgb']
            delta=r['seq']-prev['seq']
            r['lost']=max(0,delta-1)
            r['reversal']=int(delta<=0)
            for off in (0,11):
                sample=gyro(t,y,prev['stamp']+off*MS,r['stamp']+off*MS) if (
                    delta==1 and r['dt']['driver']<=150) else None
                r[off]=sample
                r['band'+str(off)]=('missing' if sample is None else 'high' if abs(sample[0])>.5
                                     else 'quiet' if sample[1]<.05 else 'other')
        def record(x):
            return dict(camera=cam,seq=x['seq'],window=x['window'],board_ns=x['stamp'],
                        score=x['reason'],mad=round(x['mad'],6),**x['dt'],
                        band11=x['band11'],wz11=round(x[11][0],6) if x[11] else None)
        for name in ('start','active','turns',*(r[0] for r in turns)):
            rr=rows[1:2] if name=='start' else rows[2:] if name=='active' else [
                x for x in rows[2:] if x['window']==name or name=='turns' and x['window']!='outside']
            for k in ('driver','dq','rx','buffer','mad'):
                vals=[x['mad'] if k=='mad' else x['dt'][k] for x in rr]
                metrics.append(dict(camera=cam,window=name,metric=k,n=len(rr),**stats(vals),
                                    max_seq=rr[int(np.argmax(vals))]['seq']))
            details.append(dict(camera=cam,window=name,n=len(rr),**{k:sum(values(rr,k)) for k in
                ('lost','reversal','repeat','identical','reduced','strip','frozen')},
                **{k:values(rr,'reason').count(k) for k in ('quick','six','raw2','alarm')}))
            if name.startswith('D'):
                failures.append(dict(kind='peak_mad',**record(max(rr,key=lambda x:x['mad']))))
            if name not in ('active','turns'):continue
            for off in (0,11):
                for label in ('high','quiet','other','missing','valid'):
                    group=[x for x in rr if x['band'+str(off)]==label or label=='valid' and x[off]]
                    ok=[x for x in group if x[off]]
                    corr=np.corrcoef([abs(x[off][0]) for x in ok],values(ok,'mad'))[0,1] if len(ok)>=3 else None
                    motion.append(dict(camera=cam,period=name,offset_ms=off,band=label,n=len(group),
                                       unknown=values(group,'vote').count(2),**stats(values(group,'mad')),
                                       abs_wz_mad_r=round(float(corr),6) if corr is not None else None))
        for x in rows[1:]:
            if max(x['dt'].values())>120 or not x[11] or x['lost'] or x['reversal'] or x['identical'] or (
                    x['window']!='outside' and x['vote']==2):
                failures.append(dict(kind='check',**record(x)))
    write(dest,'间隔跳变',metrics)
    write(dest,'内容',details)
    write(dest,'运动分层',motion)
    write(dest,'复核',failures)


def injected(dest,pair,t,y,turns):
    out=[]
    for name,a,b in turns:
        for length in (200,500,5088):
            end=a+length*MS
            require(end<b,'turn length')
            simulated=[]
            for rows in pair:
                clock=values(rows,'stamp')
                i,j=np.searchsorted(clock,[a,end])
                span=rows[i-1:j]
                n=len(span)-1
                stale=persistent(values(span,'seq'),values(span,'stamp'),[True]*n)
                strip=hints(np.ones(n,bool),np.zeros(n,bool))
                simulated.append((n,span[0]['vote'],sum(strip),next(
                    ((x['stamp']-a)/MS for x,v in zip(span,stale) if v),None)))
            result=gyro(t,y,a+11*MS,end+11*MS)
            delay=[x[3] for x in simulated]
            out.append(dict(window=name,duration_ms=length,imu_wz_integral_rad=round(result[0]*length/1000,6)
                            if result else None,**{k+'_'+col:f for k,items in zip(CAM,simulated)
                            for col,f in zip(('n','donor_vote','strip','delay_ms'),items)},
                            both_delay_ms=max(delay) if None not in delay else None))
    write(dest,'人为重复',out)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    require(not any(dest.iterdir()),'output must be empty')
    pair,(t,y,turns)=acquire()
    ports(pair)
    skew(dest,pair,turns)
    support(dest,pair,turns)
    transitions(dest,pair,t,y,turns)
    injected(dest,pair,t,y,turns)
    arrivals(dest,pair,turns)


def arrivals(dest,pair,turns):
    """First instant repeated content can be checked at board dequeue, before inference."""
    out=[]
    for window,a,b in turns:
        for length in (200,500,5088):
            stamps=[]
            for rr in pair:
                i=int(np.searchsorted(values(rr,'stamp'),a))
                candidate=rr[i+1]
                require(candidate['stamp']<a+length*MS and i>=1,'two repeats')
                stamps.append((candidate['stamp']+candidate['dq']-candidate['driver']-a)/MS)
            out.append(dict(window=window,length_ms=length,video0_dq_ms=stamps[0],video2_dq_ms=stamps[1],
                            both_dq_ms=max(stamps),in_window=int(max(stamps)<length)))
    write(dest,'出队下界',out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
