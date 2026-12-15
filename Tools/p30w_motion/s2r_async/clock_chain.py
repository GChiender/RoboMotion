"""Reconstruct a non-overlapping causal critical path for each delivered pair."""
from .clock_tools import *
import sqlite3,math
from bisect import bisect_left
import numpy as np

M=1000000
def window(u,a,b):
    return bisect_right(u,b)-bisect_right(u,a)

def run():
    s,out,old=paths()
    db=sqlite3.connect((s/'时间对齐/逐帧IMU.sqlite3').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    ts,w=zip(*db.execute('SELECT send_ns,wz FROM imu ORDER BY id'))
    times=(np.asarray(ts)-ts[0])*1e-9
    integral=np.r_[0,np.cumsum(np.diff(times)*.5*(np.array(w[:-1])+w[1:]))]
    def spin(t):
        j=bisect_right(ts,t)-1
        dt=(t-ts[j])*1e-9
        return integral[j]+dt*(w[j]+.5*dt*(w[j+1]-w[j])/(times[j+1]-times[j]))
    orig={(r['camera'],int(r['seq'])):r for r in read(out/'原片.csv')}
    clocks=read(out/'逐帧时钟.csv')
    flt=sorted(int(r['at_ns']) for r in read(signed(old,'faults.csv')))
    full=lines(signed(old,'full.jsonl'))
    gpu=lines(signed(old,'gpu.jsonl'))
    outrows=[];views=[];prev=None
    for n,(a,g) in enumerate(zip(full,gpu,strict=True)):
        f=clocks[2*n:2*n+2];images=[orig[k,n] for k in ['video0','video2']]
        col=lambda k:[int(x[k]) for x in images]
        b=col('board_ns');err=col('conversion_ns')
        v=col('raw_ns');dq=col('dequeue_ns');r=col('host_ns')
        est=[int(x['stamp_ns']) for x in f]
        t=min(est);sub=t-max(err);rx=max(r);ready=g['done']
        need(a['seq']==n==g['seq'] and a['received_ns']==rx and g['due']==r and ready==a['ready_ns']
          and t==a['stamp_ns'] and a['age_ns']==ready-t and a['conversion_ns']==max(err),'identity')
        need(all(int(x['strict']) for x in f)==a['strict_links'],'strict')
        need(a['alarm']==any(u['full']['alarm'] for u in g['views']),'alert')
        for j,(im,u) in enumerate(zip(images,g['views'],strict=True)):
            need(im['sha256']==u['sha256']==a['views'][j]['sha256'] and u['camera']==im['camera'],'identity')
            own=[g[k][j] for k in ('due','arr','begin','end')]+[g['infer'],g['first'][j],g['complete'][j],ready]
            latency(own)
            nxt=int(orig[im['camera'],n+1]['raw_ns']) if n+1<len(full) else None
            views.append(dict(seq=n,camera=im['camera'],dequeue_minus_next=dq[j]-nxt if nxt else None,
                source_wait=dq[j]-v[j],rx_residual=r[j]-est[j]-(dq[j]-v[j]),wait_for_peer=rx-r[j],
                replay_launch=own[1]-r[j],decode_wait=own[2]-own[1],read_decode=own[3]-own[2],join_gpu=own[4]-own[3],
                side_first=own[5],side_complete=own[6],first_flag=int(u['first']['alarm']),full_flag=int(u['full']['alarm'])))
        # Follow the branch whose physical JPEG arrived last. Branch switching is explicit at the join.
        j=r.index(rx)
        path=[sub,est[j],est[j]+dq[j]-v[j],rx,g['arr'][j],g['begin'][j],g['end'][j],max(g['end']),
              g['infer'],max(g['first']),ready]
        stages=dict(zip(('camera_join','capture','transfer','schedule','decode_wait','read_decode','peer_tail',
             'gpu_wait','first_both','finish'),latency(path),strict=True))
        need(sum(stages.values())==ready-sub and (not prev or g['infer']>=prev['ready_ns']),'timeline')
        sync=abs(b[0]-b[1])+sum(err)
        applicable=all(x['right'] for x in f)
        support=int(all(x['status']=='matched' for x in f))
        maxsk=abs(v[0]-v[1])
        gain=math.degrees(spin(max(b))-spin(min(b))) if applicable else None
        prior=ts[int(f[1]['left'])-1]
        left_age=max(b)-prior
        before=prev['stamp_ns']-prev['conversion_ns'] if prev else None
        alarm_at=min([r[0] for r in a['early']],default=ready) if a['alarm'] else None
        outrows.append(dict(seq=n,region=a['region'],stamp_ns=t,lower_estimate_ns=sub,received_ns=rx,
            ready_ns=ready,shift_ns=g['shift'],oldest_gyro_earlier_age=left_age,older_gyro_adequate=int(left_age<=10*M),
            sql_online=support,prior_strict=int(a['strict_links']),bad='|'.join(a['invalid']),
            observed_skew=b[0]-b[1],raw_skew=v[0]-v[1],raw_margin=10*M-maxsk,board_margin=10*M-sync,
            raw_board_delta=abs(maxsk-abs(b[0]-b[1])),join_skew=int(common(*b,*err,10*M)),
            rx_skew=r[0]-r[1],reported_gyro_increment_deg=gain,
            bracket_holes=sum(x['status']=='imu_gap' for x in f),faults_in_frame=window(flt,sub,ready),
            faults_delivery=window(flt,prev['ready_ns'] if prev else sub,ready),alarm=int(a['alarm']),
            alert_ready=alarm_at,first_hint=min((e[0] for e in a['early']),default=None),
            **stages,age=ready-sub,remaining=250*M-(ready-sub),
            interval=ready-prev['ready_ns'] if prev else None,
            prior_budget=250*M-(rx-before) if prev else None,
            shortfall=ready-before-250*M if prev else None))
        prev=a
    need(len(views)==10602,'coverage')
    write(out/'两侧.csv',views);write(out/'逐对预算.csv',outrows)
    print('paired',len(outrows),'score age p95',np.percentile([r['age'] for r in outrows],95)/M)
if __name__=='__main__':run()
