"""Read-only diagnosis of archived P30W stop windows."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from s2r_drift import watch
from s2r_precision import matrix
from s2r_jointloop import land


ROOT = Path(__file__).resolve().parents[3]
SWEEP = ROOT/'unit_tests/task_p30w_s2r_sweep/main'
COAST = ROOT/'unit_tests/task_p30w_s2r_coast/main'
SOURCE = (SWEEP/'原带核验/任务.csv', COAST/'汇总/积分.csv')
SITES = ('S604','T702','T714')
STRATEGIES = ('straight','pulse','predict')
WHEELS = ('FL','FR','RL','RR')
LEVEL = 1.e-10


def require(flag,why):
    if not flag:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def sources():
    jobs = {}
    for root,table in zip((SWEEP,COAST),SOURCE,strict=True):
        with table.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                site = row['site']
                if site not in SITES or row['kind']!='avoid_clear':
                    continue
                plan = 'standard' if site=='S604' else 'new'
                if row['plan']!=plan:
                    continue
                mode = row.get('strategy','straight')
                path = root/row['source']
                require(path.name=='trace.npz' and path.resolve().is_relative_to(root.resolve()),'path')
                require((site,mode) not in jobs and row['phase']=='empty' and row['chosen']=='0','selection')
                jobs[site,mode] = dict(**row,path=path,scene=(SWEEP if site=='S604' else COAST)/'地图/地图.json')
                jobs[site,mode]['strategy'] = mode
    require(set(jobs)=={(s,m) for s in SITES for m in STRATEGIES},'incomplete group')
    for site in SITES:
        for mode in STRATEGIES:
            yield jobs[site,mode]


def delta(x,y):
    return np.rad2deg(np.arctan2(np.sin(x-y),np.cos(x-y)))


def final_zero(cmd):
    active = np.flatnonzero(np.max(abs(cmd),axis=1)>LEVEL)
    require(len(active)>0 and active[-1]+1<len(cmd) and np.isfinite(cmd).all(),'missing zero')
    return int(active[-1]+1)


def differential(ff,z):
    """Half-open window of actual MIT feedforward differences. Common effort is excluded."""
    selected = np.flatnonzero(np.ptp(ff[z:],axis=1)>LEVEL)+z
    if not len(selected):
        return None,None
    require(np.all(np.diff(selected)==1) and selected[-1]+1<len(ff),'non-contiguous or truncated pulse')
    return int(selected[0]),int(selected[-1]+1)


def check_clock(obs,n):
    require(obs.shape==(n,20) and np.isfinite(obs).all() and
            np.array_equal(obs[:,0],np.arange(n)*20),'observation clock')


def check_gyro(obs,gyro):
    require(gyro.shape==(len(obs),5) and np.isfinite(gyro).all() and
            np.array_equal(gyro[:,0],obs[:,0]) and np.array_equal(gyro[:,1]+5,obs[:,0]) and
            np.max(abs(gyro[:,4]-obs[:,5]))<=5.01e-6,'gyro clock or value')


def motion(path,doc):
    d = path.parent.parent
    with np.load(path,allow_pickle=False) as f:
        obs,cmd,req = f['observations'],f['command'],f['requested']
        n = len(cmd)
        state = np.vstack((f['warm'][-1,:13],f['plant'][:,:13]))
        wheels = np.vstack((np.zeros(4),f['plant'][:,-4:]))
        mit,forces,effort = f['mit'][:,-4:],f['forces'][159:][:,[0,2,1,3]],f['torques']
        snapshots = f['ranges']
        require(tuple(f['axis'][-4:])==tuple(w+'_foot_joint' for w in WHEELS),'wheel order')
    with np.load(d/'hold.npz',allow_pickle=False) as f:
        clock = f['clock'][160:]
        mu = f['mu'][159:][:,[0,2,1,3]]
    check_clock(obs,n)
    with np.load(d/'async.npz',allow_pickle=False) as f:
        check_gyro(obs,f['gyro'][159:-1])
    require(req.shape==cmd.shape==(n,3) and state.shape==(n+1,13) and mit.shape==(n,4,6) and
            mu.shape==forces.shape==wheels.shape==(n+1,4) and np.array_equal(clock[:,0],obs[:,0])
            and all(np.isfinite(x).all() for x in (cmd,req,state,mit,forces,wheels,clock,effort,mu)),'data')
    require(doc['events'][-1]['ms']==20*n,'final boundary')
    w,x,y,q = state[:,3:7].T
    yaw = np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q))
    difference = abs(delta(obs[:,4],yaw[:-1]))
    require(difference.max()<=np.rad2deg(5.01e-6),'heading clock')
    return obs,cmd,req,state,wheels,mit,forces,effort,clock,mu,snapshots,yaw


def scans(base,scene,obs,yaw,z,end,reason):
    """Refit every archived dual strip of the final stop through first REVIEW."""
    with np.load(base/'monitor.npz',allow_pickle=False) as f:
        stamps,depth,ticks = f['stamps'],f['depth'],f['ticks'][160:]
    require(np.array_equal(ticks[:,0],obs[:,0]+20) and ticks[z-1,1]==0 and
            np.all(ticks[z:,1]==1),'monitor anchor')
    actual = load(base/'monitor.json')
    rows = []
    gauge = watch.Watch()
    start = (z+1)*20
    with matrix.scenario('lens'):
        gate = watch.GeometryGate(scene)
        for t in range(start,end+1,20):
            pair = None
            if t>start and (t-start)%100==0:
                j, = np.flatnonzero(stamps[:,0]==t)
                _,capture,*prior = stamps[j]
                require(capture==t-100 and np.array_equal(prior,obs[int(capture)//20,2:5]),'scan clock')
                frame = dict(stamp_ms=int(capture),calibration=matrix.optics.CAL,depth_mm=depth[j])
                pair = watch.observe(t,gate,frame,prior)
            verdict = gauge.update(t,True,pair)
            require(bool(verdict)==(t==end and reason=='drift_rotation'),'first veto')
            if pair is None:
                continue
            at,_,fit = pair
            if not rows:
                anchor = fit
            change = abs(delta(fit['yaw_rad'],anchor['yaw_rad']))
            bound = change + anchor['yaw_pad_deg'] + fit['yaw_pad_deg']
            require(abs(bound-gauge.yaw)<1.e-9 and gauge.upper<=.05,'drift recomputation')
            rows.append(dict(watch_stamp_ms=at,watch_ms=t,watch_initial_ms=start,
                             watch_initial_pad_deg=anchor['yaw_pad_deg'],watch_pad_deg=fit['yaw_pad_deg'],
                             watch_change_deg=change,watch_bound_deg=bound,watch_distance_bound_mm=gauge.upper*1e3,
                             truth_stamp_change_deg=delta(yaw[at//20],yaw[z+1]),
                             truth_read_change_deg=delta(yaw[t//20],yaw[z+1]),alarm=verdict or ''))
    require(actual['first_alarm']==(end if gauge.fault else None) and actual['alarm']==gauge.fault,'alarm')
    return rows


def arrival(doc,scene,depth,obs,z):
    """Keep goal-based checks separate from relative rotation checks."""
    geometry = doc['geometry']
    require(len(geometry)==len(depth),'arrival frames')
    result = dict(arrival_ms=None,arrival_stamp_ms=None,arrival_error_deg=None,arrival_pad_deg=None,
                  arrival_bound_deg=None,arrival_bound_mm=None,arrival_allow=None)
    check = geometry[-1]
    t = check['ms']
    if t<z*20:
        return result
    gate = land.GeometryGate(scene)
    at = t-100
    frame = dict(stamp_ms=at,depth_mm=depth[-1],calibration=land.CALIBRATION)
    require(np.array_equal(check['prior'],obs[at//20,2:5]),'arrival clock')
    r = gate.check(t,frame,check['prior'],check['goal'])
    require(r==check['result'] and r['age_ms']==100,'arrival mismatch')
    distance = 1000*(r['error_m']+r['position_pad_m'])
    bound = r['error_deg']+r['yaw_pad_deg']
    require(distance<=80 and r['allow']==(bound<=5),'unexpected failure')
    return dict(arrival_ms=t,arrival_stamp_ms=at,arrival_error_deg=r['error_deg'],
                arrival_pad_deg=r['yaw_pad_deg'],arrival_bound_deg=bound,
                arrival_bound_mm=distance,arrival_allow=r['allow'])


def references(key,cmd,state,wheels,obs,clock,yaw,z):
    """All sustained zero windows. Same-site duplicate prefixes are counted once downstream."""
    quiet = abs(cmd).max(axis=1)<=LEVEL
    edges = np.flatnonzero(np.diff(np.r_[False,quiet,False])).reshape(-1,2)
    hasher = hashlib.sha256()
    cursor = 0
    for i,j in edges:
        i,j = int(i),int(j)
        if not i or j-i<7:
            continue
        for stream in (cmd,state,wheels,obs,clock):
            hasher.update(stream[cursor:i+6].tobytes())
        cursor = i+6
        # Include the final endpoint and controller inputs, not the command at +120 ms.
        stamp = hasher.copy()
        for stream in (state,wheels,obs,clock):
            stamp.update(stream[i+6].tobytes())
        fr = wheels[i:i+7,1]
        gz = state[i+6,12]
        yield dict(**key,step=int(obs[i,1])+1,zero_ms=i*20,span_ms=(j-i)*20,terminal=int(i==z),
                   prefix=stamp.hexdigest(),fr_reversal=int(fr[0]>0 and fr.min()<0),
                   fast_spin=int(abs(gz)>=.15),gz120_rad_s=gz,fr_min_rad_s=fr.min(),
                   gyro120_rad_s=obs[i+6,5],drift120_deg=delta(yaw[i+6],yaw[i]))


def analyze(row):
    path,site,mode = row['path'],row['site'],row['strategy']
    base = path.parent.parent
    scene = load(row['scene'])[site]
    files = [path,path.with_name('review.json'),base/'result.json',base/'monitor.json',base/'monitor.npz',base/'hold.npz']
    doc,result,mon = map(load,files[1:4])
    files.append(base/'async.npz')
    require(site==result['site']==doc['layout']==scene['id']==mon['site'] and result['model']=='sr9' and
            result['meta']['angle']==-2.25 and result['surface']=='DW','plant configuration')
    require(row['trace']==result['npz']==mon['trace']==sha(path) and sha(files[1])==result['decision'] and
            sha(files[5])==result['proof_sha'] and sha(files[4])==mon['monitor'] and
            sha(files[6])==result['additional'],'integrity')
    obs,cmd,req,state,wheels,mit,forces,effort,clock,mu,depth,yaw = motion(path,doc)
    z = final_zero(cmd)
    request = final_zero(req)
    idx = int(obs[z-1,1])
    h = doc['tasks'][idx][2]
    key = dict(site=site,strategy=mode)
    reason = doc['reason']
    require(row['reason']==reason==result['end']==mon['reason'],'source status')
    review = next(e['ms'] for e in doc['events'] if e['status']=='REVIEW')
    receipt = next((r['ms'] for r in doc['replies'] if r['index']==idx and r['accepted']),None)
    first_stop = next((k*20 for k in range(z,len(obs)) if obs[k,6]),None)
    onset,withdraw = differential(mit[:,:,2],z)
    require(z>=request and z*20<review and (mode=='straight')==(onset is None) and
            not cmd[z:].any() and not req[z:].any() and not mit[z:,:,:2].any() and
            not mit[z:,:,3].any() and (mit[z,:,4]==8).all() and
            (mit[z+1:,:,4]==12).all() and (mu[z-8:]==1.).all(),'unexpected stop')
    require(all(r['status']=='REVIEW' and not r['permit'] for r in doc['events'] if r['ms']>=review),
            'review transition')
    require(idx+1==(24 if site=='S604' else 27) and
            receipt==next((int(a[0]) for a in obs[z:] if a[1]!=idx),None),'receipt timing')
    gates = scans(base,scene,obs,yaw,z,review,reason)
    check = arrival(doc,scene,depth,obs,z)
    require((receipt is None and not check['arrival_allow']) or
            (check['arrival_allow'] and receipt==check['arrival_ms']),'receipt')
    require((site=='S604' and reason=='geometry_outside_arrival' and check['arrival_ms']==review)
            or (site!='S604' and reason=='drift_rotation' and gates[-1]['alarm']=='rotation'),'veto')
    err = delta(yaw,h)
    def ms(t):
        return None if t is None else t*20
    def at(t):
        return None if t is None else err[t//20]
    reversal = next((i for i in range(z,z+7) if wheels[i,1]<0),None)
    j = review//20
    peak = z+int(np.argmax(np.abs(state[z:j+1,12])))
    summary = dict(**key,reason=reason,trace=row['trace'],step=idx+1,heading_goal_deg=np.rad2deg(h),
            request_ms=ms(request),zero_ms=ms(z),fr_reverse_ms=ms(reversal),peak_gz_ms=ms(peak),
            pulse_ms=ms(onset),withdraw_ms=ms(withdraw),stop_ms=first_stop,receipt_ms=receipt,
            review_ms=review,end_ms=ms(len(obs)),**check,**gates[-1],previous_bound_deg=gates[-2]['watch_bound_deg'],
            yaw_request_deg=err[request],yaw_zero_deg=err[z],yaw120_deg=err[z+6],yaw400_deg=err[z+20],
            yaw_pulse_deg=at(ms(onset)),yaw_withdraw_deg=at(ms(withdraw)),yaw_stop_deg=at(first_stop),
            yaw_receipt_deg=at(receipt),yaw_exposure_deg=at(gates[-1]['watch_stamp_ms']),yaw_review_deg=err[j],
            yaw_end_deg=err[-1],yaw_change120_deg=delta(yaw[z+6],yaw[z]),
            yaw_change_review_deg=delta(yaw[j],yaw[z]),yaw_post_review_deg=delta(yaw[-1],yaw[j]),
            max_heading_sensor_gap_deg=abs(delta(yaw[z:-1],obs[z:,4])).max(),
            gyro0_rad_s=obs[z,5],gyro120_rad_s=obs[z+6,5],gz0_rad_s=state[z,12],gz120_rad_s=state[z+6,12],
            peak_gz_rad_s=state[peak,12],fr120_rad_s=wheels[z+6,1],wheel_peak0_nm=effort[z,0],
            load_span0_n=np.ptp(forces[z]),speed_span0_rad_s=np.ptp(wheels[z]))
    records = []
    for i in range(request-2,len(obs)):
        tick = dict(**key,ms=i*20,elapsed_ms=20*(i-z),step=int(obs[i,1])+1,
            vx_request_m_s=req[i,0],wz_request_rad_s=req[i,2],vx_cmd_m_s=cmd[i,0],wz_cmd_rad_s=cmd[i,2],
            yaw_error_deg=err[i],yaw_change_deg=delta(yaw[i],yaw[z]),odometry_error_deg=delta(obs[i,4],h),
            gz_rad_s=state[i,12],gyro_rad_s=obs[i,5],kd=mit[i,0,4],wheel_peak_nm=effort[i,0],
            stop=int(obs[i,6]),trip=int(obs[i,18]),permitted=int(obs[i,17]))
        for side,rate,seen,normal,ff in zip(WHEELS,wheels[i],clock[i,5:9],forces[i],mit[i,:,2],strict=True):
            tick.update({side+'_rad_s':rate,side+'_feedback_rad_s':seen,side+'_normal_n':normal,side+'_ff_nm':ff})
        records.append(tick)
    refs = list(references(key,cmd,state,wheels,obs,clock,yaw,z))
    require(refs[-1]['terminal']==1,'last stop')
    summary.update(prefix120=refs[-1]['prefix'],
                   post_withdraw_deg=None if withdraw is None else delta(yaw[-1],yaw[withdraw]),
                   post_withdraw_ms=None if withdraw is None else 20*(len(obs)-withdraw),
                   post_receipt_deg=None if receipt is None else delta(yaw[-1],yaw[receipt//20]),
                   acquisition_to_review_deg=delta(yaw[j],yaw[j-5]))
    return dict(summary=summary,records=records,scans=[dict(**key,**g) for g in gates],controls=refs,
                inputs=files,tasks=doc['tasks'])


def gather():
    jobs = list(sources())
    items = [analyze(r) for r in jobs]
    for i in range(0,len(items),3):
        a,b,c = items[i:i+3]
        require(a['tasks']==b['tasks']==c['tasks'],'non-matching plans')
    rows = {'summary':[r['summary'] for r in items]}
    for table in ('records','controls','scans'):
        rows[table] = [v for r in items for v in r[table]]
    unique = {}
    for sample in rows['controls']:
        unique.setdefault((sample['site'],sample['prefix']),sample)
    rows['unique'] = list(unique.values())
    inputs = {*SOURCE,*(j['scene'] for j in jobs),*(path for r in items for path in r['inputs'])}
    inputs.update(Path(m.__file__) for m in (land,watch,matrix,matrix.mount,matrix.optics))
    rows['inputs'] = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(inputs)}
    return rows


def report(rows):
    names = dict(straight='直线保持',pulse='限时差动',predict='提前差动')
    sample = rows['summary']
    lines = ['# 三张异常图的回零复盘','',
        '**九次中止都有持续的模拟机身右转。** 回零时体轴角速度约 −0.035 rad/s，120 ms 后达到 −0.186 至 −0.217 rad/s。'
        '此时机身已额外右转约 0.9° 至 1.0°，差动最早才刚开始。100 ms 的几何帧延迟改变报出时间，无法解释连续增大的姿态误差。','',
        '## 回零后发生了什么','',
        '下表以速度 command 首个全零拍为 0，时刻单位 ms。签收针对 S604 第 24 步、T702 和 T714 第 27 步。'
        '差动区间含开始、不含结束，取实际 MIT 四轮前馈出现差分至差分消失。撤掉差动后仍有速度阻尼。'
        '停稳列取首次观察到的 stop 标志，表示满足原有窗口。破折号表示该事件未发生。','',
        '|地图|控制|差动区间|停稳|签收|触发帧采样|复核|记录终点|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in sample:
        def time(key):
            return str(r[key]-r['zero_ms']) if r[key] is not None else '—'
        span = '—' if r['pulse_ms'] is None else time('pulse_ms')+'–'+time('withdraw_ms')
        cols = ['stop_ms','receipt_ms','arrival_stamp_ms' if r['site']=='S604' else 'watch_stamp_ms',
                'review_ms','end_ms']
        lines.append('|'+ '|'.join([r['site'],names[r['strategy']],span,*map(time,cols)])+'|')
    lines += ['',
        'T702 两次签收后 80 ms 进入复核，触发帧早在签收前 20 ms 已采样。T714 的这段间隔为 200 ms，触发帧拍在签收后 100 ms。'
        '这四次均未启动下一段。提前差动已在签收前撤掉，仍发生漂移。S604 三次均未签收第 24 步。','',
        '## 两个角度门槛','',
        '以下全部单位为度，方向误差取机身航向减制动前原目标，负号表示向右。'
        '到点取绝对目标误差加一帧余量。停车监测取相对回零后 20 ms 基准的旋转量，加首末两帧余量。'
        '每一项均沿用原阈值 5°。相对列取复核时已送达的末帧。到点列如有值，取本步实际验收帧。','',
        '|地图|控制|回零|+120 ms|+400 ms|复核时|记录终点|到点界|相对界|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    fields = ('yaw_zero_deg','yaw120_deg','yaw400_deg','yaw_review_deg','yaw_end_deg',
              'arrival_bound_deg','watch_bound_deg')
    for r in sample:
        values = ['—' if r[k] is None else ('**%.4f**' if k.endswith('bound_deg') and r[k]>5
                                            else '%.4f') % r[k] for k in fields]
        lines.append('|'+ '|'.join([r['site'],names[r['strategy']],*values])+'|')
    earlier,ends = ([v for v in rows['unique'] if v['terminal']==f] for f in (0,1))
    gap = max(r['max_heading_sensor_gap_deg'] for r in sample)
    def group(values):
        return [len(values),sum(x['fr_reversal'] for x in values),sum(x['fast_spin'] for x in values),
                sum(x['fast_spin'] and x['fr_reversal'] for x in values)]
    lines += ['',
        'S604 已带入约 −1.27° 初始误差，即使相对旋转量合格，到点绝对误差也会超限。两张 T 图回零时接近目标航向。'
        '相对变化约 4.31° 至 4.39°，加两帧合计约 0.69° 后越界。'
        'T714 直线保持仅超出约 0.0026°，保留原判定，这条边界记录对模型和估计误差敏感。','',
        '## 撤力后至记录结束','',
        '表中仍以速度回零为起点。采样到复核一列只计触发帧那 100 ms 内的物理航向变化。'
        '签收、撤力两列均计算至轨迹末尾，时窗彼此重叠，不能把这些角度相加。负号表示继续右转。','',
        '|地图|控制|触发帧采样到复核 °|签收到记录尾 °|撤力后时长 ms|撤力到记录尾 °|',
        '|---|---|---:|---:|---:|---:|']
    for r in sample:
        cols = ['acquisition_to_review_deg','post_receipt_deg','post_withdraw_ms','post_withdraw_deg']
        values = ['—' if r[k] is None else str(r[k]) if k.endswith('_ms') else '%.4f' % r[k] for k in cols]
        lines.append('|'+'|'.join([r['site'],names[r['strategy']],*values])+'|')
    lines += ['',
        '限时差动在 T702 已经进复核后 100 ms 才撤完，在 T714 刚好与复核同时撤完。'
        '六条有差动的轨迹在撤完后仍右转约 0.41° 至 0.60°。末帧只代表保留到的时间点，不能当作无限期静止。','',
        '## 制动线索及对照','',
        '九次末段都在回零前 140 ms 收到零请求。纵向速度指令从 0.15 m/s 逐拍降到零，'
        '回零时四轮转速仍约 0.54 至 1.76 rad/s。轮速阻尼由 3 变为 8，下一拍为 12。'
        '回零首拍轮轴力矩峰值约 9.4 至 14.1 N·m。右前轮在 +60 ms 首次转为负速，到 +120 ms 左前轮仍为正速。'
        '所有末段均在 DW −2.25° 坡面，回零前 160 ms 至记录末尾的四轮接触采样均为 μ=1。'
        '接触法向载荷和转速存在轮间差异，记录无法单独识别阻尼、坡度、滑移和载荷各自的贡献。','',
        '建议先在仿真中对照提前缓降进站速度，观察回零时轮间速度差、+120 ms 角速度和两个角度界。'
        '对比签收前后，观察撤掉差动后的残余旋转。仅推迟签收仍会遇到原来采样到的超限帧。','',
        f"九条记录共有 {len(rows['controls'])} 个至少持续到 +120 ms 的回零窗。同图控制、运动和观测输入前缀相同的窗口合并，"
        '统计回零时右前轮正向且在 120 ms 内转为负向、+120 ms 体轴 |gz| ≥ 0.15 rad/s。','',
        '|窗口|去重数|右前反向|高角速度|同时出现|','|---|---:|---:|---:|---:|']
    for label,group_rows in [('同轨较早停车',earlier),('最后中止段',ends)]:
        lines.append('|'+label+'|'+'|'.join(map(str,group(group_rows)))+'|')
    lines += ['',
        '三图的直线与限时方案均有相同的 +120 ms 前缀。S604 和 T702 提前方案在更早的步骤已经分岔，'
        'T714 三组前缀相同。前缀去重后的停点仍有路径相关性。0.15 rad/s 取自观察这些反例后的诊断，'
        '需在独立数据上复验。三张失败图只供离线排查，不代表实际发生率或真机性能。','',
        '## 时标与追溯','',
        f'回零至各自末拍，观测航向和同拍四元数航向最大差 {gap:.7f}°。'
        '陀螺原时标比拍头早 5 ms，轮反馈按原仿真子步约早 2 ms，均与拍头物理状态分列。'
        '保持器 XY 队列为 100 ms，航向维持当前拍。到点与漂移检查分别从两种存档深度和各自标定重算，'
        '两者的采样时间均早于接收时间 100 ms。深度和先验同源于仿真。体轴 gz 不直接等于世界航向的一阶导数。','',
        '逐拍表从零请求前 40 ms 开始。每行速度、姿态是命令生效前的状态，载荷是上一拍末子步，'
        '力矩峰值属于随后 20 ms。最后一个命令之后的终态见逐次表。'
        '控制反馈与力矩按 FL、FR、RL、RR 排列，法向力由原文件 FL、RL、FR、RR 重排。','',
        '[逐次时标](九次复盘.csv) · [四轮逐拍](逐拍.csv) · [漂移深度重算](漂移扫描.csv) · '
        '[较早停车与末段](停车对照.csv) · [输入路径和摘要](证据.json)','']
    return '\n'.join(lines)


def build(dest):
    rows = gather()
    dest.mkdir()
    for name,key in [('九次复盘','summary'),('逐拍','records'),('漂移扫描','scans'),('停车对照','controls')]:
        batch = rows[key]
        with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=batch[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(batch)
    info = dict(device=False,offline=True,period_ms=20,files=rows['inputs'],
                counts={key:len(rows[key]) for key in ('summary','records','scans','controls','unique')})
    (dest/'证据.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (dest/'复盘.md').write_text(report(rows))
    print(info['counts'])


if __name__=='__main__':
    build(Path(sys.argv[1]))
