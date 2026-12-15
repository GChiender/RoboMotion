"""Tie original D pair availability to the signed older offline GPU replay."""
import csv,json
from io import StringIO
import numpy as np
from .link import M,require
from .link_source import RAW,SETS,read
from .link_stream import stats,rounded

VIS=RAW.parent/'P30W_仿真训练'/SETS['D'][0]/'视觉'
FILES={
 '本台图像时序01/gpu.jsonl':'c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616',
 '图像交付核对01/逐帧时钟.csv':'dc67628f89cc3a025aedbe9d41d10ea87006183cf21b15f8e5461b773a926023',
 '图像交付核对01/逐对预算.csv':'2ab6fa8f195e6cac0534e50a2917681add5915a5188b7cfdb449f5a5e6400ce4',
 '图像交付核对01/原片.csv':'15f3fc676b4a97f0484fe24704fa9b3d99db3d6b48ed402afbad61cd40177280'}


def archive(path):
    return read(VIS/path,pin=FILES[path]).decode('utf-8-sig')


def table(item):
    rows=csv.DictReader(StringIO(archive('图像交付核对01/'+item+'.csv')))
    return list(rows)


def replay(data,out,groups,event,tables):
    ledger=table('逐对预算')
    frames=table('逐帧时钟')
    originals=sorted(table('原片'),key=lambda r:(int(r['seq']),r['camera']))
    logs=map(json.loads,archive('本台图像时序01/gpu.jsonl').splitlines())
    require(len(frames)==len(originals)==2*len(ledger)==10602,'D length')
    col=lambda k:np.array([int(x[k]) for x in ledger],dtype=np.int64)
    sub,rx,done=map(col,['lower_estimate_ns','received_ns','ready_ns'])
    for i,(g,row) in enumerate(zip(logs,data,strict=True)):
        require(g['seq']==i==int(ledger[i]['seq']) and g['done']==done[i] and
                max(g['due'])==rx[i]<=g['infer']<=done[i],'GPU sequence')
        starts=[]
        for j,cam in enumerate(('video0','video2')):
            f=frames[2*i+j]
            orig=originals[2*i+j]
            seq,v,q,h,wall,size,_,error=map(int,row[1-j])
            require(cam==f['camera']==orig['camera']==g['views'][j]['camera'] and
                    g['views'][j]['sha256']==orig['sha256'] and i==seq==int(f['seq'])==int(orig['seq']) and
                    h==g['due'][j]==int(orig['host_ns']) and q==int(orig['dequeue_ns']) and
                    (v,wall,size,error)==tuple(int(orig[k]) for k in ('raw_ns','board_ns','length','conversion_ns')),
                    'D camera identity')
            # Independent IMU-only estimate even when the final tail is no longer admissible.
            require(h-int(out['lag'][i,1-j])==int(f['imu_anchor']),'prior IMU envelope')
            start=min(h-(q-v),*(int(f[k+'_anchor']) for k in ('imu','state','target')))
            require(start==int(f['stamp_ns']),'prior timing')
            starts.append(start)
        require(min(starts)-max(row[:,7])==sub[i],'prior pair')
    age=rx-sub
    after=done-rx
    tail=age-out['board']
    require(np.all(age==col('camera_join')+col('capture')+col('transfer')) and
            np.all(tail>=0) and np.all(done-sub==col('age')),'replay sum')
    base=out['base_floor']
    local=out['local_floor']
    witnesses(data,out,age,tables)
    groups=dict(groups,seq7=out['seq']>=7)
    metrics=dict(board_pair=out['board'],same_pair_floor=base,local_floor=local,existing_transfer=col('transfer'),
                 paired_transfer=tail,host_imu=out['candidate_imu'],host_prior=age,
                 prior_minus_imu=age-out['candidate_imu'],post_rx=after,full_replay=done-sub,
                 prior_history_deficit=np.maximum(0,local-age),historical_floor_with_post=local+after)
    for label,ix in groups.items():
        for k,y in metrics.items():
            tables['D回放'].append(dict(window=label,metric=k,**stats(y[ix])))
        direct=ix[1:]&ix[:-1]
        if not np.any(direct):
            continue
        for condition,reduction in [('observed',np.zeros_like(rx)),
                                    ('history_floor_stress',np.minimum(age-local,0)),
                                    ('half_after_dq',tail//2),
                                    ('zero_after_dq',tail),('zero_post_rx',after),
                                    ('zero_both',tail+after)]:
            ref=sub+reduction if condition=='history_floor_stress' else sub
            shifted=done if condition=='history_floor_stress' else done-reduction
            age_at=shifted-ref
            excess=(shifted[1:]-ref[:-1]-250*M)[direct]
            tables['D预算'].append(dict(window=label,scenario=condition,n=int(ix.sum()),
                median_ms=stats(age_at[ix])['p50'],p95_ms=stats(age_at[ix])['p95'],
                late250=int((age_at[ix]>250*M).sum()),steps=len(excess),bridge=int((excess<=0).sum()),
                gap_p50_ms=stats(excess)['p50'],gap_p95_ms=stats(excess)['p95'],max_gap_ms=stats(excess)['max']))
    for i in np.flatnonzero(event!=''):
        f,b=data[i]
        tables['D接入'].append(dict(window=event[i],seq=int(f[0]),front_v4l2_ns=f[1],rear_v4l2_ns=b[1],
              front_dq_ns=f[2],rear_dq_ns=b[2],front_rx_ns=f[3],rear_rx_ns=b[3],
              front_bytes=f[5],rear_bytes=b[5],pair_floor_ms=rounded(base[i]/M),
              pair_imu_est_ms=rounded(out['candidate_imu'][i]/M),pair_prior_est_ms=rounded(age[i]/M),
              gpu_after_rx_ms=rounded(after[i]/M),history_floor_ms=rounded(local[i]/M),
              history_stress_ms=rounded(out['local_stress'][i]/M),imu_conflict=int(out['conflict'][i]),
              prior_below_local=int(age[i]<local[i]),prior_below_stress=int(age[i]<out['local_stress'][i])))
    for label,ix in groups.items():
        r=age[ix]
        tables['D映射检查'].append(dict(window=label,n=len(r),below_pair=int((r<base[ix]).sum()),
            below_history=int((r<local[ix]).sum()),below_stress=int((r<out['local_stress'][ix]).sum()),
            max_gap_ms=rounded(max(0,np.max(local[ix]-r)/M))))
    require(len(tables['D接入'])==401,'command window')
    return age


def witnesses(data,out,age,tables):
    """Independent branch-by-branch past-only check using the original D sequence indices."""
    q,h=data[:,:,2],data[:,:,3]
    labels=('front','rear')
    for i in range(len(data)):
        dq=q[i].max()
        rx=h[i].max()
        board=out['board'][i]
        tail=age[i]-board
        pair=max(int(rx-h[i,k]-dq+q[i,k]) for k in (0,1))
        worst=out['local_floor'][i]-board
        stress=out['local_stress'][i]-board
        f,b=map(int,(q[i].argmax(),h[i].argmax()))
        extra={}
        score=[]
        relaxed=[]
        for k,side in enumerate(labels):
            lo=int(np.searchsorted(q[:,k],dq-5000*M))
            delta=rx-h[lo:i+1,k]
            depart=dq-q[lo:i+1,k]
            diff=delta-depart
            j=int(np.argmax(diff))
            score.append(int(diff[j]))
            relaxed.append(int((delta*100//101-depart).max()))
            extra.update({side+'_first':lo,side+'_witness':lo+j,side+'_tail_ns':max(0,score[-1])})
        require(pair+board==out['base_floor'][i] and worst==max(score) and
                stress==max(relaxed),'D per-side witness')
        tables['D全段界'].append(dict(seq=i,board_ns=board,prior_age_ns=age[i],prior_tail_ns=tail,
             pair_tail_ns=pair,history_tail_ns=worst,stress_tail_ns=stress,
             history_deficit_ns=max(0,worst-tail),last_dq=labels[f],last_rx=labels[b],
             witness_side=labels[int(score[1]>score[0])],**extra))
