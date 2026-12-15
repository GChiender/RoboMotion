"""Offline D only. Recompute angular drift on each side of the archived V10 pairs."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from math import radians,degrees,sin
from bisect import bisect_right
from .spin import Motion,MS,latest,cap_degrees,seen_at,forecast
from s2r_linkbudget.budget import delivered,expiry,CALL,TTL

TESTS=Path(__file__).resolve().parents[3]/'unit_tests'
HERE=TESTS/'task_p30w_s2r_rate/spin'
ROOT=(Path.home() / 'Workspace/RoboDog/实验')
SESSION='手动双向三圈_20261212T100859Z'
SIM=ROOT/'P30W_仿真训练'/SESSION
VIDEO=SIM/'视觉/本台图像时序01'
INPUTS={
    SIM/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
    ROOT/'P30W_动作整理'/SESSION/'主操作段_原频率.npz':'3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc',
    VIDEO/'full.jsonl':'d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca',
    VIDEO/'frames.jsonl':'78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6',
    VIDEO/'faults.csv':'6da46e05350d80c80c87c4692bd070e05ce071034c3368c3e85ab4ef7f2e2c36',
    TESTS/'task_p30w_s2r_linkbudget/main/诊断/阶段.csv':'208f16e9b5662c7ebd977005394428589ed9e24a13a88d5bc6ca7c9963434827'}
CAMS=['video0','video2']
WHEELS=['FL','RL','FR','RR']
def require(condition, why):
    if not condition:raise ValueError(why)

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read():
    for p,h in INPUTS.items():require(p.resolve()==p and digest(p)==h,p)
    master,part,full,frames,faults,phase=INPUTS
    def arrays(name,names):
        with np.load(name,allow_pickle=False) as z:return {k:z[k] for k in names.split()}
    a=arrays(master,'send_ns mono_ns dq err_num raw_imu_send_ns raw_imu_mono_ns raw_imu raw_cmd_send_ns raw_cmd raw_target_send_ns raw_target_mono_ns raw_target joint_names imu_fields target_fields')
    b=arrays(part,'turn_command_board_ns gamepad_board_ns gamepad cmd_board_ns cmd imu_board_ns imu state_board_ns state target_board_ns target video0_board_ns video2_board_ns video0_sequence video2_sequence')
    require([a['joint_names'][i] for i in range(3,16,4)]==[w+'_foot_joint' for w in WHEELS]
          and not a['err_num'].any() and a['target_fields'][1]=='velocity'
          and list(a['imu_fields'])==['ax','ay','az','wx','wy','wz','qx','qy','qz','qw'],'schema')
    for short,prefix,name in [('imu','raw_imu_','raw_imu'),('state','','dq'),('cmd','raw_cmd_','raw_cmd'),('target','raw_target_','raw_target')]:
        t=a[prefix+'send_ns']
        sub=b[short+'_board_ns']
        idx=t.searchsorted(sub)
        require(np.all(np.diff(t)>0) and np.array_equal(t[idx],sub) and
                np.array_equal(a[name][idx],b[short] if short!='state' else b[short][:,:,1]),'master join')
    for t in (a['raw_imu_mono_ns'],b['gamepad_board_ns']):
        require(np.all(np.diff(t)>0),'nonmonotone sensor times')
    def lines(f):
        return [json.loads(line) for line in f.read_text().splitlines()]
    pairs,views=lines(full),lines(frames)
    def rows(f):
        with f.open(encoding='utf-8-sig') as stream:yield from csv.DictReader(stream)
    stops=sorted(int(r['at_ns']) for r in rows(faults))
    clocks={m:{} for m in ('native','proposal')}
    for row in rows(phase):
        m=row.pop('mode')
        if m in clocks:clocks[m][int(row['seq'])]={k:int(v) for k,v in row.items()}
    require(len(pairs)==5301 and len(views)==10602 and all(list(row)==list(range(7,5301)) for row in clocks.values()),'length')
    return a,b,pairs,views,stops,clocks

def label(t,turns):
    return next(('D'+str(i) for i,(l,r) in enumerate(turns,7) if l<=t<r),'rest')

def host_to_board(t,h,g):
    # Independent *time mapping*, not an independent sensor. Includes IMU transport delay.
    i=h.searchsorted(t)
    if i==0 or i==len(h) or h[i]-h[i-1]>20*MS or g[i]-g[i-1]>10*MS:return None
    return int(g[i-1])+round((t-int(h[i-1]))*int(g[i]-g[i-1])/int(h[i]-h[i-1]))

def gap(t,start,stop,cap):
    i,j=t.searchsorted(start,'right')-1,t.searchsorted(stop)
    return i<0 or j>=len(t) or bool((np.diff(t[i:j+1])>cap).any())

def controls(a,b,out,t,suffix):
    # Do not hold gamepad data beyond the source clip. Cadence checks are data quality, not device thresholds.
    for name,ts,values,limit in (
        ('pad',b['gamepad_board_ns'],b['gamepad'],61*MS),
        ('cmd',a['raw_cmd_send_ns'],a['raw_cmd'],41*MS),
        ('dq',a['send_ns'],a['dq'][:,3::4],4*MS),
        ('mit',a['raw_target_send_ns'],a['raw_target'][:,3::4,1],4*MS)):
        i=latest(ts,t,limit) if t<=ts[-1] else None
        out[name+'_sample_age_ns'+suffix]=int(t-ts[i]) if i is not None else None
        for k,field in enumerate('xyw' if name in ('pad','cmd') else WHEELS):
            out[name+'_'+field+suffix]=round(float(values[i,k]),9) if i is not None else None

def frames_table():
    a,b,pairs,views,stops,clocks=read()
    t=a['raw_imu_send_ns']
    sensor=Motion(t,a['raw_imu'])
    turns=b['turn_command_board_ns'].tolist()
    zero=views[14]['v4l2_ns']
    arrivals=[(a[k+'send_ns'],a[k+'mono_ns']) for k in ('raw_imu_','','raw_target_')]
    require(all(np.all(np.diff(h)>=0) for _,h in arrivals),'host packet order')
    for i,p in enumerate(pairs):
        rear,front=views[2*i:2*i+2]
        f,r=front['board_ns'],rear['board_ns']
        start=p['stamp_ns']
        end=p['ready_ns']
        require(p['seq']==rear['seq']==front['seq']==i and f<r and p['stamp_ns']==front['stamp_ns']<rear['stamp_ns']
               and [rear['camera'],front['camera']]==CAMS and [x['sha256'] for x in p['views']]==[rear['sha256'],front['sha256']]
               and p['age_ns']==end-start and p['received_ns']==max(rear['host_ns'],front['host_ns']),'sequence or timestamps')
        joined=f+p['received_ns']-start
        stop=f+p['age_ns']
        alt=host_to_board(end,a['raw_imu_mono_ns'],t)
        dq=f+max(v['v4l2_ns']+v['dequeue_ns'] for v in (front,rear))-front['v4l2_ns']
        require(r<=dq<=joined<=stop,'noncausal')
        last=max(dq,seen_at(arrivals,end))
        tick=proposal=hyp_tick=miss=pmiss=None
        if i>=7:
            n,q=(clocks[k][i] for k in ('native','proposal'))
            require(n['front']==q['front']==front['v4l2_ns']-zero and n['rear']==q['rear']==rear['v4l2_ns']-zero
                  and n['dq']-n['front']==dq-f and n['rx']-n['front']==joined-f and n['end']-n['front']==p['age_ns']
                  and q['end']==q['rear']+115*MS,'profile')
            for c in (n,q):
                require(delivered(c['end'])==c['tick'] and (c['tick']>expiry(c['prior']))==c['miss'],'handover')
            tick=stop+n['tick']-n['end']
            proposal=f+q['end']-q['front']
            hyp_tick=proposal+q['tick']-q['end']
            miss,pmiss=n['miss'],q['miss']
        faults=bisect_right(stops,end)-bisect_right(stops,start)
        skew=sensor.measure(f,r)
        for v in (front,rear):
            camera=v['camera']
            stamp=v['board_ns']
            if 4473<=i<=5048:
                require(b[camera+'_sequence'][i-4473]==i and b[camera+'_board_ns'][i-4473]==stamp,'clip linkage')
            window=label(stamp,turns)
            out=dict(seq=i,camera=camera,window=window,segment=p['region'],stamp_ns=stamp,finish_board_est_ns=stop,
                age_ns=stop-stamp,service_ns=end-p['received_ns'],pair_gap_ns=r-f,margin_ns=p['conversion_ns'],
                board_map_delta_ns=None if alt is None else alt-stop,
                alarm=int(p['alarm']),person=int(p['people_risk']),strict=int(p['strict_links']),
                invalid='|'.join(p['invalid']),telemetry_faults=faults,miss=miss,proposal_miss=pmiss,
                turn_edge=int(any(stamp<x<=stop for limits in turns for x in limits)),
                wheel_gap=int(gap(a['send_ns'],stamp,stop,4*MS)),mit_gap=int(gap(a['raw_target_send_ns'],stamp,stop,4*MS)),
                imu_gap=int(gap(t,stamp,stop,10*MS)),pair_deg=None if skew is None else skew[0])
            for kind,at in [('dq',dq),('rx',joined),('seen',last),('finish',stop),('tick',tick),('alt',alt),('proposal',proposal),('budget_tick',hyp_tick)]:
                value=sensor.measure(stamp,at) if at is not None else None
                out[kind+'_age_ns']=None if at is None else at-stamp
                out[kind+'_deg']=None if value is None else value[0]
                if kind=='seen':
                    out['seen_sweep_deg']=None if value is None else value[2]
                if kind=='finish':
                    out['gyro_deg']=None if value is None else value[1]
                    out['sweep_deg']=None if value is None else value[2]
                    out['unit_chord_mm']=None if value is None else 2000*sin(radians(abs(value[0]))/2)
            for ms in (0,20):
                pred=forecast(sensor,a['raw_imu_mono_ns'],stamp,end,ms*MS)
                when,estimate,sweep=pred or (None,None,None)
                future=sensor.measure(stamp,when+ms*MS) if pred else None
                out['last_imu_age_ns']=when-stamp if pred else None
                out['last_imu_sweep_deg']=sweep
                out['estimate'+str(ms)+'_deg']=estimate
                out['reference'+str(ms)+'_deg']=future[0] if future else None
                out['error'+str(ms)+'_deg']=estimate-future[0] if future else None
            for tag,rate in [('018',.18),('060',.60)]:
                out['limit_'+tag+'_deg']=cap_degrees(rate,stop-stamp)
            controls(a,b,out,stamp,'')
            controls(a,b,out,stop,'_end')
            yield {k:round(v,9) if type(v) is float else v for k,v in out.items()}

def stats(rows):
    out=[]
    for k in ['age_ns','service_ns','dq_age_ns','rx_age_ns','tick_age_ns','seen_age_ns','pair_gap_ns',
              'board_map_delta_ns','last_imu_age_ns','proposal_age_ns','budget_tick_age_ns',
              'pair_deg','dq_deg','rx_deg','finish_deg','tick_deg','seen_deg','seen_sweep_deg','sweep_deg',
              'gyro_deg','alt_deg','proposal_deg','budget_tick_deg','unit_chord_mm','limit_018_deg','limit_060_deg',
              'last_imu_sweep_deg','reference0_deg','error0_deg','reference20_deg','error20_deg',
              'pad_w','cmd_w','dq_FL','dq_RL','dq_FR','dq_RR','mit_FL','mit_RL','mit_FR','mit_RR',
              'alt_minus_finish_deg','gyro_minus_finish_deg','seen_minus_finish_ns','max_wheel_residual']:
        if '_minus_' in k:
            dst,rest=k.split('_minus_');src,unit=rest.split('_')
            x=dst+'_'+unit if unit=='deg' else dst+'_age_ns'
            y=src+'_'+unit if unit=='deg' else src+'_age_ns'
            values=[r[x]-r[y] for r in rows if r[x] is not None and r[y] is not None]
        elif k=='max_wheel_residual':
            values=[max(abs(r['mit_'+w]-r['dq_'+w]) for w in WHEELS)
                    for r in rows if r['mit_FL'] is not None and r['dq_FL'] is not None]
        else:values=[r[k] for r in rows if r[k] is not None]
        if not values:continue
        v=np.array(values,dtype='f8')
        if k.endswith('_ns'):
            v/=MS
            k=k[:-3]+'_ms'
        pct=np.percentile(abs(v),[50,95,100])
        out.append(dict(metric=k,n=len(v),signed_mean=round(float(v.mean()),7),
            abs_p50=round(float(pct[0]),7),abs_p95=round(float(pct[1]),7),abs_max=round(float(pct[2]),7),
            above_5deg=int(sum(abs(v)>5)) if k.endswith('_deg') else None))
    return out

def aggregate(table):
    turns=[r for r in table if r['window']!='rest']
    require(len(table)==10602 and [sum(r['window']=='D'+str(i) for r in turns) for i in range(7,11)]==[201,206,200,198],'counts')
    require(all(r['miss']==1 and r['proposal_miss']==0 and r['finish_deg'] is not None for r in turns),'latency')
    require(all(r['pad_w'] is not None and r['cmd_w'] is not None and r['mit_FL'] is not None and r['dq_FL'] is not None for r in turns),'sensors')
    clean=[r for r in turns if not (r['turn_edge'] or r['telemetry_faults'] or r['wheel_gap'] or r['mit_gap'] or r['imu_gap']
              or not r['strict'] or r['invalid'])]
    groups={'all':table,'turns':turns,'steady_window':clean,
            'edge':[r for r in turns if r['turn_edge']],
            'after_zero':[r for r in turns if r['cmd_w_end']==0],
            'full_input':[r for r in turns if abs(r['pad_w'])==1],
            'small_input':[r for r in turns if abs(r['pad_w'])<=.18],
            'clock_conflict':[r for r in turns if r['seen_age_ns']>r['age_ns']]}
    for case in ('D7','D8','D9','D10'):
        groups[case]=[r for r in turns if r['window']==case]
    for name in CAMS:
        groups[name]=[r for r in turns if r['camera']==name]
    counts=[]
    metrics=[]
    for tag,rows in groups.items():
        counts.append(dict(group=tag,frames=len(rows),pairs=len(set(r['seq'] for r in rows)),
            missing=sum(r['finish_deg'] is None for r in rows),invalid=sum(bool(r['invalid']) for r in rows),
            non_strict=sum(not r['strict'] for r in rows),alarm=sum(r['alarm'] for r in rows),
            native_miss=sum(r['miss']==1 for r in rows),no_tick=sum(r['miss'] is None for r in rows),
            proposal_miss=sum(r['proposal_miss']==1 for r in rows),
            estimate_before_seen=sum(r['seen_age_ns']>r['age_ns'] for r in rows),
            **{k:sum(bool(r[k]) for r in rows) for k in ['telemetry_faults','wheel_gap','mit_gap','imu_gap','turn_edge']}))
        metrics.extend(dict(group=tag,**item) for item in stats(rows))
    return counts,metrics

def generate(out):
    data=list(frames_table())
    counts,metrics=aggregate(data)
    out.mkdir()
    def write(name,rows):
        with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write('逐帧',data)
    write('范围',counts)
    write('分组',metrics)
    write('输入',[dict(name=str(k),sha256=h) for k,h in INPUTS.items()])
    write('例外',[dict(seq=r['seq'],camera=r['camera'],window=r['window'],invalid=r['invalid'],
              gap=r['imu_gap'],timing=r['telemetry_faults'],clock_lead_ns=r['seen_age_ns']-r['age_ns'],
              turn_edge=r['turn_edge'],finish=r['finish_deg'],alternative=r['alt_deg'],received=r['last_imu_sweep_deg'])
             for r in data if r['invalid'] or r['imu_gap'] or r['telemetry_faults'] or r['turn_edge']
             or r['seen_age_ns']>r['age_ns']])
    print('D archive',counts[0],counts[1])

def main(arg):
    import tempfile
    if arg=='verify':
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)/'recreate'
            generate(temp)
            for p in temp.iterdir():
                require(digest(p)==digest(HERE/'正式'/p.name),p.name)
            print('MATCH 5 tables, 10602 views, 805 turn views')
    else:generate(Path(arg))

if __name__=='__main__':
    main(sys.argv[1])
