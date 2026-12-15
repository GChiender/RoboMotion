"""Post hoc validation only. Geometry is never an input to the candidate detector."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
from s2r_newaisle.closed_metrics import geometry,measure
from s2r_newaisle.texture_run import digest,write,require
from .common import Gate,Freeze,CASES
from .common_extend import ARMS

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_crossdepth/common'
DESIGN='a42809159a552075369f07d51c129cf974f575ea8899a4c7626362b743a0b3a7'
HEALTH='b2637e949287d85024ea56097327e21097bcd6ff7c55bc6001a88591a52346a2'

def load(path):return json.loads(path.read_text())

def first(mask):
    ii=np.flatnonzero(mask)
    return int(ii[0])*20 if len(ii) else None

def one(root,name):
    p,=root.rglob(name)
    return p

def validate_stream(path,job,o,cap):
    doc=load(path/'stream.json')
    mode=job.split('_')[0]
    require(doc['job']==job,'job')
    f=Freeze(mode)
    g=Gate()
    chroma={}
    wide=[]
    counts=dict(front=0,rear=0,depth=0)
    prev={}
    drops=set(map(tuple,doc['drops']))
    expected=set()
    for name,t,x,h,held in doc['captured']:
        require(held==f.active(name,t),'fault window')
        if held:
            require(prev[name]==h,'donor')
            counts[name]+=1
            if mode=='expired':expected.add(('depth' if name=='depth' else 'pair',t))
        else:
            require(h==x,'unexpected change')
            prev[name]=x
        if name=='depth':
            if ('depth',t) not in drops:wide.append((t,h))
        else:chroma[t,int(name=='rear')]=h
    require(drops==expected,'drops')
    with np.load(one(path,'K632-rgb.npz')) as r:
        clock=r['clock'];rgb=r['rgb']
        require(len(chroma)==len(clock)==len(rgb),'RGB length')
        for row,pixel in zip(clock,rgb):
            require(sha256(pixel.tobytes()).hexdigest()==chroma[tuple(row[:2])],'RGB')
    ix=0
    require(len(doc['monitor']) in (len(o),len(o)+1),'monitor')
    for i,(t,serial,a,stamp,b,pred,ok,fault,x,y) in enumerate(doc['monitor']):
        require(t==i*20 and cap[serial,3]<=t*1e6 and ('pair',cap[serial,1]) not in drops,'image delivery')
        if i<len(o):
            require(o[i,15]==serial and bool(o[i,18])==bool(fault),'observation')
            if not fault:require(np.allclose(o[i,2:4],(x,y),atol=1e-6),'estimate')
        j=ix
        while ix<len(wide) and wide[ix][0]+80<=t:ix+=1
        vote=g.tick(t,serial,chroma.get((cap[serial,1],0)),wide[j:ix],(x,y))
        require(vote==pred and g.views['front'][2]==a and g.views['depth'][0]==stamp and
                g.views['depth'][2]==b,'causal delivery')
    mismatches=0
    if mode=='total':
        for t,raw,sent,out in load(path/'range_input.json'):
            require(f.range_read(t,raw)==sent,'range input')
            if t%40==0:mismatches+=int(raw!=sent)
    return counts,mismatches,next((m[0] for m in doc['monitor'] if m[5]),None)

def audit(root,job,extended):
    path=root/('continued' if extended else '')/job/'ok/K632/单穿'
    require(digest(path/'设计.json')==DESIGN,'design')
    cfg=load(path/'设计.json')
    b,s,k=cfg['jobs'][0][:3]
    require(s=='K632' and cfg['device'] is False,'offline')
    c=cfg['cases'][b]['cfg']['conditions'][k][s]
    rec,=load(path/'回执.json')
    trace=one(path,'trace.npz')
    body=one(path,'K632-body.npz')
    viz=one(path,'K632-visible.json')
    rgb=one(path,'K632-rgb.npz')
    review=one(path,'review.json')
    hold=one(path,'hold.npz')
    asyncfile=one(path,'async.npz')
    pins=dict(job=job,extended=int(extended),design=DESIGN,trace=digest(trace),body=digest(body),
              rgb=digest(rgb),review=digest(review),monitor=digest(viz),stream=digest(path/'stream.json'),
              hold=digest(hold),clock=digest(asyncfile))
    r=rec['rec']['record']
    require(r['pose']==pins['body'] and r['record']['trace']==pins['trace'] and
            r['record']['exposure']==pins['rgb'] and rec['events']==pins['monitor'],'receipts')
    if job.startswith('clean'):require(pins['trace']==HEALTH,'clean drift')
    with np.load(trace) as tr,np.load(hold) as h,np.load(body) as z,np.load(asyncfile) as au:
        q=z['q'];o=tr['observations'];cmd=tr['command'];req=tr['requested']
        pp=tr['plant'];cap=au['capture'];mit=tr['mit']
        peak=h['peak_xy'][160:];spin=h['peak_spin'][160:]
        require(len(cmd)==len(o)==len(pp)==len(peak)==len(spin)==len(mit)
                and np.array_equal(o[:,0],np.arange(len(o))*20)
                and np.array_equal(q[40::40],pp[:len(q[40::40]),:7]),'clock')
    require(rec['friction']['steps']==(len(o)+160)*40 and rec['friction']['arm']=='C05_v100','plant')
    counts,muted,shadow=validate_stream(path,job,o,cap)
    if extended:
        prior=one(root/job,'trace.npz')
        with np.load(prior) as tr:
            n0=len(tr['command'])
            require(n0<len(o) and all(np.array_equal(x[:n0],tr[key]) for key,x in
                    [('command',cmd),('observations',o),('plant',pp),('mit',mit),('requested',req)]),'prefix')
    doc=load(review);events=doc['events']
    after=[e for e in events if 8800<=e['ms']<16660]
    event=next(e for e in after if not e['permit'])
    stop=next((e['ms'] for e in after if 'STOP' in e['effects']),None)
    phase=next((x[0] for x in load(viz)['audit'] if x[2]=='watch'),None)
    fault=first(o[:,18])
    last=len(o)*20
    turn=first((o[:,0]>=8800)&(o[:,17]==0))
    zero=first((o[:,0]>=8800)&~cmd.any(1))
    resume=first((o[:,0]>=turn)&(o[:,17]>0))
    if fault is not None:
        require(not req[fault//20:].any() and not cmd[zero//20:].any() and resume is None
                and not any(e['permit'] for e in events if e['ms']>=fault)
                and all(o[fault//20:,18]) and events[-1]['status']=='REVIEW','latch')
    inside,gap=geometry(q,c)
    n=min(len(o),(c['reference']+3999)//20)
    zone=inside[:40*n+1]
    active=(peak>.01)|(spin>.05)
    physical_stop=int(np.flatnonzero(active[:n])[-1]+1)*20
    # Last active sample before entry, and any subsequent movement in the screening window.
    early,overlap,lead=measure(zone,active[:n])
    entry=float(np.flatnonzero(zone)[0])*.5 if zone.any() else None
    if entry is not None:physical_stop=int(entry-early)
    late=first((o[:,0]>=physical_stop)&active)
    restored=9300 if job.startswith(('short','expired')) else 14500
    restored_at=first((o[:,15]>=6+restored//100)&(o[:,0]>=restored))
    ev=dict(job=job,extended=int(extended),end_ms=last,front_held=counts['front'],rear_held=counts['rear'],
        depth_held=counts['depth'],range_mismatch=muted,shadow_ms=shadow,trip_ms=fault,watch_ms=phase,
        range_ms=first(o[:,10]==0),image_ms=first(o[:,11]),graph_stop_ms=stop,look=event['look'],
        revoke_ms=turn,command_zero_ms=zero,still_ms=physical_stop,next_motion_ms=late,entry_ms=entry,
        exit_ms=float(np.flatnonzero(zone)[-1]+1)*.5 if entry is not None else None,
        lead_ms=early,window_lead_ms=lead,overlap_ms=overlap if entry is not None else None,
        gap_mm=round(gap,3) if entry is not None else None,restored_read_ms=restored_at,
        enabled_again_ms=resume,stale_release=int(resume is not None and (restored_at is None or resume<restored_at) and counts['front']>0),
        final=events[-1]['status'],result=doc['reason'],hit=int(bool(doc['hit'])),steps=rec['friction']['steps'])
    return ev,pins

def compare(root,mode,results):
    old=mode+'_old'
    new=mode+'_guard'
    a=results[old];b=results[new]
    cutoff=b['trip_ms'] or a['end_ms']
    p,q=[root/k/'ok/K632/单穿' for k in (old,new)]
    camera=[]
    for folder in (p,q):
        obs=load(folder/'stream.json')
        camera.append([r for r in obs['captured'] if r[1]<cutoff])
    require(camera[0]==camera[1],'input disagreement before trigger')
    with np.load(one(p,'trace.npz')) as x,np.load(one(q,'trace.npz')) as y:
        for k in ('command','mit','plant','observations'):
            require(np.array_equal(x[k][:cutoff//20],y[k][:cutoff//20]),'prefix '+k)
        if b['trip_ms'] is None:require(a['end_ms']==b['end_ms'],'unexpected difference')
    return dict(mode=mode,prefix_ms=cutoff,same_raw_payloads=len(camera[0]),old_revoke_ms=a['revoke_ms'],
        guard_revoke_ms=b['revoke_ms'],old_stop_ms=a['still_ms'],guard_stop_ms=b['still_ms'],
        old_release_ms=a['enabled_again_ms'],guard_release_ms=b['enabled_again_ms'],
        old_stale_release=a['stale_release'],guard_stale_release=b['stale_release'],
        old_result=a['result'],guard_result=b['result'])

def run(out,root):
    rows=[];sources=[];results={}
    for extended,arms in [(False,CASES),(True,ARMS)]:
        for job in arms:
            a,p=audit(root,job,extended)
            rows.append(a);sources.append(p)
            if not extended:results[job]=a
    all_modes=('clean','expired','pair','short','front','all','total')
    pairs=[compare(root,k,results) for k in all_modes]
    extended={r['job']:r for r in rows if r['extended']}
    require(all(r['entry_ms'] and r['overlap_ms']==0 and r['enabled_again_ms'] is None
                and r['restored_read_ms'] and r['result'] in ('side_lost','frozen_observations')
                and r['next_motion_ms'] is None and r['final']=='REVIEW' for r in extended.values()),'extended latch')
    require([r['job'] for r in rows if r['stale_release']]==['total_old'],'stale diagnosis')
    old=results['total_old'];new=extended['total_guard']
    require(old['enabled_again_ms']==14200 and old['range_mismatch'] and old['trip_ms'] is None
           and old['graph_stop_ms'] is None and old['look']=='wait' and old['shadow_ms']==9060
           and new['trip_ms']==9060 and new['still_ms']==10060,'trigger')
    summary=dict(device=False,independent_validation=False,sites=['K632'],new_layouts=0,
          model='C05_v100',normal_horizon=len(CASES),continued=len(ARMS),modes=len(all_modes),
          steps=sum(x['steps'] for x in rows),stale_old=1,stale_guard=0,
          guard_review=sum(a['final']=='REVIEW' for job,a in results.items() if job.endswith('_guard')),
          finish_old=sum(a['final']=='COMPLETED' for job,a in results.items() if job.endswith('_old')),
          finish_guard=sum(a['final']=='COMPLETED' for job,a in results.items() if job.endswith('_guard')),
          old_early_ms=14500-old['enabled_again_ms'],old_early_vs_read_ms=old['restored_read_ms']-old['enabled_again_ms'],
          guard_latch_ms=new['trip_ms']-8800,guard_still_ms=new['still_ms']-8800,
          guard_lead_ms=new['lead_ms'],guard_post_read_ms=new['end_ms']-new['restored_read_ms'])
    out.mkdir(parents=True)
    for name,data in [('闭环',rows),('来源',sources),('对照',pairs)]:write(out/(name+'.csv'),data)
    (out/'汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (out/'报告.md').write_text(report(results,extended,summary))

def report(r,aux,s):
    lines=[]
    for name in ('clean','expired','pair','short','front','all','total'):
        label={'clean':'正常','expired':'丢包','pair':'双摄','short':'短冻结','front':'前摄与深度','all':'双摄与深度','total':'双摄、深度与距离'}[name]
        for new in (False,True):
            job=name+('_guard' if new else '_old')
            a=aux.get(job,r[job])
            values=(label,'候选' if new else '原版',a['trip_ms'],a['watch_ms'],a['range_ms'],a['graph_stop_ms'],
                   a['revoke_ms'],a['command_zero_ms'],a['still_ms'],a['entry_ms'],a['lead_ms'],
                   a['enabled_again_ms'],a['final'])
            lines.append('| '+' | '.join('—' if v is None else str(v) for v in values)+' |')
    return f"""# K632 共同失效时，巡检会不会在画面恢复前重新启动

**会。** 原版在双摄、监视深度和距离一起冻结时，于 14200 ms 恢复通行，比传感器恢复早 {s['old_early_ms']} ms，比新的双摄帧到达早 {s['old_early_vs_read_ms']} ms。期间实际机身在 {r['total_old']['next_motion_ms']} ms 重新运动。目标在 {r['total_old']['exit_ms']} ms 已离开监测区，这次未出现运动与入区重叠。原版虽完成任务，仍记为一次误恢复。

候选保护在 9060 ms 报告冻结，比故障开始晚 260 ms。9380 ms 速度命令归零，10060 ms 起机身保持静止，较目标入区早 {s['guard_lead_ms']} ms。双摄恢复交付后又观察 {s['guard_post_read_ms']} ms，未再放行。任务停在人工复核。本次 7 组配对，原版完成 {s['finish_old']} 组，候选完成 {s['finish_guard']} 组并锁止 {s['guard_review']} 组。

## 从首报到停稳

时间均为仿真毫秒。空项代表本窗口没有该事件。复核组使用延长记录，原终止点另见闭环表。距离列是独立延迟的仿真走廊占用，广角和近场共用一张深度图。

| 故障 | 逻辑 | 故障锁止 | 广角 | 距离 | STOP | 撤权 | 零速令 | 停稳 | 入区 | 提前 | 再放行 | 结果 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(lines)}

仅双摄冻结时，广角在 9260 ms 预警，9400 ms 发出 STOP。深度也冻结时，原版到 9600 ms 因航向观察等待而撤销许可，10580 ms 已停稳。独立距离在 11820 ms 才报警。连距离也冻结时，原始距离有 {r['total_old']['range_mismatch']} 次采样与重放值不同，原版同样进入航向等待，随后误恢复。丢包则由既有深度时限触发 side_lost。

## 输入和限制

以 K632 历史设计、原机 URDF、C05_v100 及原有双摄传输延迟从头运行。起始于 8800 ms，重复上一次前摄或双摄整帧和指定观测载荷，保持新时标。短冻结与丢包在 9300 ms 恢复，其余故障在 14500 ms 恢复。丢包组抑制双摄配对及深度投递。双摄是两路合成 RGB，外置广角深度与走廊测距也为仿真输入，未验证实机有冗余传感器。

候选只按新到达的前摄和深度帧计算载荷指纹。至少连续 3 帧和 5 帧完全相同，且最近 200 ms 估计位移大于 2 mm 才锁止。后摄参与原有双摄管线，未给后摄单独增加冻结判定。仅双摄冻结、静止、原地纯转、单像素扰动和局部冻结无法由此规则保证识别。已有保护始终保留。故障注入时刻、目标坐标、未冻结的原帧都未用于候选决策。

原有复核在目标入区前终止，闭环表对应空值不算通过。另做 {s['continued']} 次重跑，仅将进入复核后的最短观察由 600 延至 7600 ms，仍受原 8000 ms 上限约束。逐值核对原终止前观测、目标命令、速度命令、动力学状态和 16 轴 MIT 完全一致。表内提前量按入区前最后一个超限周期计算，静止判定平移峰值不超过 0.01 m/s、旋转峰值不超过 0.05 rad/s，按 20 ms 统计。观察至参考时刻后 3980 ms 或复核记录终点，取较早的一个。另列全窗最后超限周期对应的余量，负数提示观察期间再次运动。目标几何仅用于 0.5 ms 事后评价，目标入区与发生物理接触分开统计。

同一开发环境重复运行，不增加环境数量。候选未部署，未做独立实机验证。健康对照须与历史轨迹哈希相同。影子触发仅作原版诊断。

[逐次闭环](闭环.csv) · [相同输入对照](对照.csv) · [原件指纹](来源.csv) · [覆盖统计](汇总.json)
"""

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'试验')
