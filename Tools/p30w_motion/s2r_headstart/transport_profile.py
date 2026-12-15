"""Measure usable lead by previous completion, IMU causality and the existing ordered service."""
import json
import sys
from pathlib import Path
import numpy as np
from .transport_bench import inputs,read,save,sha,ROOT,PREV,PREVLOCK,checked,OLD
from .transport_stats import require,headroom,bracket,MS,acceleration
from s2r_split.link_source import Sources

HANDOFF=PREV.parent/'main/处理/交接.csv'
HAND_PIN='761b79b5d1f230c0ab3046494ab555e6647fe0e61f9f56eb9f25a5401f51f6ae'
SYNC=OLD.parent/'图像交付核对01/逐帧时钟.csv'
SYNC_PIN='dc67628f89cc3a025aedbe9d41d10ea87006183cf21b15f8e5461b773a926023'

def archive(pairs,frames,old,out):
    require(sha(SYNC)==SYNC_PIN,'sync')
    sync=read(SYNC)
    capture=Sources()
    streams=capture.history('D')
    edges=capture.udp()
    imu=edges[edges['f0']==0]
    tu,hu=imu['f2'].copy(),imu['f6'].copy()
    require(np.diff(tu).min()>0 and np.diff(hu).min()>0,'UDP order')
    log=list(map(json.loads,old('gpu.jsonl').read_text().splitlines()))
    full=list(map(json.loads,old('full.jsonl').read_text().splitlines()))
    faults=read(old('faults.csv'))
    before=checked(PREV,ROOT,PREVLOCK)
    gaps=read(before('正式/双路间收包.csv'))
    clock=[]
    views=[]
    times=np.sort([int(f['at_ns']) for f in faults])
    last=0
    prior_end=0
    hashes=set()
    for i,(g,p,f,gap) in enumerate(zip(log,pairs,full,gaps,strict=True)):
        require(g['seq']==f['seq']==int(p['seq'])==int(gap['seq'])==i,'sequence')
        early=int(g['due'][1]<g['due'][0])
        a,b=sorted(g['due'])
        require(b==f['received_ns'] and g['done']==f['ready_ns'] and
                g['infer']>=max(last,*g['end']),'decision')
        require(g['due']==[int(p['rear_rx']),int(p['front_rx'])],'host timing')
        group=[]
        for k,cam in enumerate(('video0','video2')):
            r,m=frames[2*i+k],sync[2*i+k]
            x=r['board_ns']
            require(g['views'][k]['sha256']==f['views'][k]['sha256']==r['sha256'] and
                    r['seq']==int(m['seq'])==i and r['camera']==cam==m['camera'],'frame')
            hashes.add(r['sha256'])
            host,dispatch,begin,done=[g[s][k] for s in ('due','arr','begin','end')]
            require(host==r['host_ns']<=dispatch<=begin<=done,'order')
            local=r['refs']
            for topic,(t,h) in streams.items():
                j=min(t.searchsorted(x,'right'),h.searchsorted(host,'right'))-1
                require(j>0 and t[j]==local[topic]['stamp_ns'] and h[j]==local[topic]['host_ns'],'telemetry match')
            t,h=streams['imu']
            left,right,valid,sup=bracket(t,h,x,a)
            current=bracket(t,h,x,host)
            require(current[2]==(local['imu']['status']=='ok') and
                    (right is None or right+1==int(m['right'])),'temporal support')
            strict=all(o['status']=='ok' and o['previous_host_gap_ns']<=20*MS and
                       o['previous_board_gap_ns']<=(10 if name=='imu' else 4)*MS for name,o in local.items())
            require(strict==r['strict'],'link gate')
            active=tu[0]<=x<=tu[-1]
            same=tu.searchsorted(local['imu']['stamp_ns'])
            hit=same<len(tu) and tu[same]==local['imu']['stamp_ns']
            group.append(dict(seq=i,camera=cam,early=int(k==early),host=host,v4l2=r['v4l2_ns'],
                board=x,lag=dispatch-host,wait=begin-dispatch,decode=done-begin,decode_done=done,
                side_hint=g['first'][k],decision=g['complete'][k],ahead=b-done,imu_age=local['imu']['age_ns'],
                imu_host=local['imu']['host_ns'],imu_early=int(local['imu']['host_ns']<=a and valid),
                refs_ready_at_first=int(max(y['host_ns'] for y in local.values())<=a),
                imu_support=int(sup),imu_right_ns=int(h[right]) if right is not None else None,
                imu_support_at_own=int(current[3]),imu_usable=int(current[2]),sql=m['status'],strict=int(strict),
                udp_bracket=int(bracket(tu,hu,x,a)[3]) if active else None,
                main_minus_udp=int(local['imu']['host_ns']-hu[same]) if hit else None,
                stamp_gap=r['v4l2_ns']-frames[2*i+k-2]['v4l2_ns'] if i else None,
                rx_gap=host-frames[2*i+k-2]['host_ns'] if i else None))
        views.extend(group)
        z=group[early]
        late=group[1-early]
        begin=z['host']+z['lag']+z['wait']
        gap_faults=int(times.searchsorted(b,'right')-times.searchsorted(a,'right'))
        room=headroom(a,b,last,z['decode_done'])
        ok=all(x['strict'] and x['refs_ready_at_first'] and x['imu_support'] for x in group)
        same_start=max(x['decode_done']+b-x['host'] for x in group)
        same_start=max(same_start,last)
        armready=max(last,*g['end'])
        clock.append(dict(seq=i,first=z['camera'],t_first=a,t_last=b,lead=b-a,
            prev_end=last if i else None,prev_overlap=max(last-a,0),paired_handoff=max(last-b,0),
            last_rx_gap=b-prior_end if i else None,first_after_pair=a-prior_end if i else None,
            first_begin=begin,first_done=z['decode_done'],first_lead=b-z['decode_done'],
            decoded_before=int(z['decode_done']<b),started_before=int(begin<b),
            peer_wait=max(0,z['decode_done']-late['decode_done']),device_wait=g['infer']-max(g['end']),
            prep_to_pair=max(g['end'])-b,first_result=min(g['first']),terminal=g['done'],
            done_after_pair=g['done']-b,window=room,
            prior_clear=max(0,b-max(last,a)),same_release_shift=same_start-armready,
            bracket_at_first=int(all(x['imu_support'] for x in group)),
            selected_at_first=int(all(x['refs_ready_at_first'] for x in group)),
            imu_before=int(all(x['imu_early'] for x in group)),strict=int(f['strict_links']),
            faults=gap_faults,quiet_main=gap['main_quiet'],quiet_udp=gap['udp_quiet'],
            diagnostic_window=room if ok and not gap_faults and i else 0,
            clean_window=room if ok and not gap_faults and i and not f['invalid'] and all(r['sql']=='matched' for r in group) else 0,
            invalid='|'.join(f['invalid']),safe_evidence=int(not f['invalid'] and f['strict_links'])))
        last=g['done']
        prior_end=b
    require(len(hashes)==10602 and len(clock)==5301,'completeness')
    save(out/'D逐对.csv',clock)
    save(out/'D侧别.csv',views)
    (out/'时间来源.json').write_text(json.dumps(dict(archive=capture.used,sync=SYNC_PIN,
         transfer=PREVLOCK,handoff=HAND_PIN),ensure_ascii=False,sort_keys=True,indent=2))

def high(projected,out,clocks):
    require(sha(HANDOFF)==HAND_PIN,'history')
    timed=[x for x in read(HANDOFF) if x['source']=='new']
    result=[]
    prior=None
    for i,(row,h) in enumerate(zip(timed,projected,strict=True)):
        v=lambda k:int(row[k])
        u=lambda k:int(h[k])
        require(v('seq')==u('seq')==7+i and v('rx_ns')==u('old') and
                v('measure_seq')==u('image_seq') and v('transfer_seq')==u('d_seq'),'schedule')
        a,b=sorted([u('rf'),u('rr')])
        require(u('join')==b and u('change')==b-v('rx_ns'),'projection')
        decoded=v('rx_ns')+v('submit_lag_ns')+v('wait_ns')+v('decode_ns')
        feature=v('ready_ns')-v('tail_ns')
        require(feature==decoded+v('handoff_ns')+v('device_stage_ns'),'stages')
        occupied=max(prior['feature']-decoded,0) if i and v('gate') else 0
        require(occupied<=v('handoff_ns'),'feature dependency')
        actual=clocks[i]
        left,right=sorted(actual)
        lead=b-a
        save_max=acceleration(lead,v('decode_ns'),occupied,prior['optimistic_gain'] if prior else 0)
        slots=prior['finish'] if prior else 0
        item=dict(k=i,seq=v('seq'),jpeg=v('measure_seq'),source=v('transfer_seq'),first='video2' if u('rf')<u('rr') else 'video0',
            first_rx=a,join=b,lead=lead,shift=u('change'),measure_rx=v('rx_ns'),
            age_at_first=a-v('previous_ns'),prior_finish=slots if i else None,
            prior_gap=a-prior['join'] if i else None,late_gap=b-prior['join'] if i else None,
            bound_rear=actual[0],bound_front=actual[1],bound_join=right,bound_first=left,
            bound_lead=right-left,bound_pad=right-v('rx_ns'),bound_idle=max(0,right-max(left,slots)),
            bound_gap=left-prior['bound_join'] if i else None,
            idle=max(0,b-max(a,slots)),held=v('gate'),prev_feature_wait=occupied,
            decode=v('decode_ns'),decoded=decoded,feature=feature,finish=v('ready_ns'),
            device=v('device_stage_ns'),tail=v('tail_ns'),queue=v('wait_ns'),
            due=v('deadline_ns'),slack=v('slack_ns'),missed=v('late'),phases=v('phases_late'),
            optimistic_gain=save_max,optimistic_slack=v('slack_ns')+save_max)
        result.append(item)
        prior=item
    require(len(result)==8074,'high cadence')
    save(out/'高频对照.csv',result)

def run(out):
    cases,pairs,projected,frames,old=inputs()
    archive(pairs,frames,old,out)
    from .transport_floor import projected as retime
    high(projected,out,retime(pairs,projected))

if __name__=='__main__':run(Path(sys.argv[1]))
