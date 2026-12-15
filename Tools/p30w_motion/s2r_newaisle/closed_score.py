"""Post-run audit of body-grid coverage, held command, exact camera input and graph decisions."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from .texture_run import OLD,read,write,digest,require,roster
from .closed import HERE,arm,ARMS
from .closed_metrics import measure,geometry
from s2r_station.evidence import matrix
from s2r_waitstation import scene

TABLE=HERE.parent/'texture/正式/逐图.csv'
PIN='90f76cf6afaf94fe2391542e74c8c090ce34a3ed167e4eab551893aa34bd704b'


def first(mask,step):
    ii=np.flatnonzero(mask)
    return int(ii[0])*step if len(ii) else None


def audit(site,width,root,fresh):
    side,_=arm(site,width)
    origin=OLD/site
    src=root/(site+'_'+str(width))/'ok'/site if fresh else origin
    prior,=[v for v in roster() if v['site']==site]
    require(digest(origin/'核验/单穿.csv')==prior['score'] and
            digest(src/'单穿/设计.json')==prior['design'],'frozen design')
    cfg=json.loads((src/'单穿/设计.json').read_text())
    b,s,k=cfg['jobs'][0][:3]
    require(s==site and not cfg['device'],'offline')
    spec=cfg['cases'][b]['cfg']['conditions'][k][s]
    entry=matrix(src,cfg)[site]
    row,photos,p,camera,rec,folder=entry
    require(row['site']==site and row['device']=='0' and row['provider']==cfg['station']['mode'],'source')
    reference=int(spec['reference'])
    n=(reference+3999)//20
    friction=rec['friction']
    require(friction['arm']=='C05_v100' and friction['steps']==(int(row['end_ms'])//20+160)*40,'plant')
    with scene.sensors('ok') as counts:
        from s2r_station.evidence import check_stop
        _,receipts=check_stop(src,site,entry,'ok',row['provider'])
    shaft=folder/(site+'-shaft.json')
    require(len(counts)==1 and counts[0]==json.loads(shaft.read_text()) and digest(shaft)==rec['shaft'],'stations')
    pins=dict(site=site,width=width,source='fresh' if fresh else 'archive',design=prior['design'],trace=row['trace'],
              rgb=row['rgb'],shaft=rec['shaft'],body=row['pose'],wide=row['images_sha'],monitor=row['messages_sha'],
              hold=row['peaks'],async_sha=row['async_sha'],verdict=digest(src/'核验/单穿.csv'),review=row['log'])
    doc=json.loads(p.with_name('review.json').read_text())
    events=doc['events'];hold=next(e for e in events if e['status']=='HOLD' and e['ms']>3000)
    body=folder/(site+'-body.npz')
    wide=folder/(site+'-visible.json')
    quiet=p.parents[1]/'hold.npz'
    asyncfile=p.parents[1]/'async.npz'
    for path,key in [(body,'body'),(wide,'monitor'),(quiet,'hold'),(asyncfile,'async_sha'),
        (folder/(site+'-wide.npz'),'wide')]:require(digest(path)==pins[key],key)
    with np.load(p) as state,np.load(quiet) as h,np.load(body) as z,np.load(asyncfile) as f:
        q=z['q'];ob=state['observations'];cmd=state['command'];req=state['requested']
        plant=state['plant'];mit=state['mit'];cap=f['capture']
        peak=h['peak_xy'][160:];spin=h['peak_spin'][160:]
        require(len(cmd)==len(peak)==len(spin)==len(plant)==len(ob)==len(mit) and
            np.array_equal(q[40::40],plant[:len(q[40::40]),:7]),'state alignment')
    inside,gap=geometry(q,spec)
    zone=inside[:40*n+1]
    onset=first(zone,.5)
    require(onset==float(row['entry_ms']) and abs(gap-float(row['gap_mm']))<1e-6,'geometry')
    require(np.array_equal(ob[:,0],np.arange(len(ob))*20),'timestamps')
    physical=(peak>.01)|(spin>.05)
    idx=np.searchsorted([e['ms'] for e in events],ob[:,0],side='right')-1
    graph=np.array([e['permit'] for e in events])[idx]
    upstream=np.array([e['upstream'] for e in events])[idx]
    metrics={}
    for key,active in [('upstream',upstream),('graph',graph),('enabled',ob[:,17].astype(bool)),
                       ('cmd',cmd.any(1)),('body',physical)]:
        early,duration,lead=measure(zone,active[:n])
        require(lead==float(row[key+'_lead_ms']) and duration==float(row[key+'_overlap_ms']),key+' duration')
        metrics[key+'_overlap_ms']=duration
        metrics[key+'_lead_ms']=lead
    # Every commanded and measured 20 ms interval from graph hold to the end of the crossing.
    clear_ms=int(onset-metrics['body_lead_ms'])
    require(hold['ms']==int(row['graph_hold_ms']) and not hold['permit'] and 'STOP' in hold['effects'],'hold')
    first_plate=int(row['first_watch_ms'])
    phase=next(v[0] for v in json.loads(wide.read_text())['audit'] if v[2]=='watch')
    require(first_plate==phase,'watch')
    with np.load(origin/prior['source']) as baseline:
        def delta(field,new):
            old=baseline[field]
            end=min(len(new),len(old))
            diff=first((old[:end]!=new[:end]).reshape(end,-1).any(axis=1),20)
            return end*20 if diff is None and len(new)!=len(old) else diff
        shifted={key+'_change_ms':delta(key,data) for key,data in [('command',cmd),('plant',plant),('mit',mit)]}
    if not width:
        require(all(v is None for v in shifted.values()) and pins['trace']==prior['trace']
                and pins['rgb']==prior['rgb'] and pins['verdict']==prior['score'],'no-op drift')
    with np.load(camera) as f:
        clock=f['clock'];rgb=f['rgb']
    require(len(clock)==len(rgb)==int(row['exact_frames']) and
            np.array_equal(clock[:,0],np.arange(len(clock))//2*100) and
            np.array_equal(clock[:,1],np.arange(len(clock))%2),'capture sequence')
    front=clock[::2]
    a=(reference-3648+99)//100;end=(reference+1440+99)//100
    sl=slice(0,width) if side=='left' else slice(96-width,96)
    donor=rgb[(a-1)*2,:,sl]
    require(np.all(rgb[2*a:2*end:2,:,sl]==donor),'stale window')
    read_at={}
    for o in ob[:n]:
        serial=int(o[15])
        if serial<0:continue
        d=cap[serial]
        if d[1]>=0:
            require(d[3]<=o[0]*1e6 and d[4]==o[13]==clock[int(d[1])//50,3],'frame delivery')
            read_at.setdefault(int(d[1]),int(o[0]))
    detail=[]
    for j in range(a-1,end+1):
        stamp=int(front[j,0])
        detail.append(dict(site=site,source=pins['source'],width=width,ms=stamp,
                read_ms=read_at.get(stamp),vote=int(front[j,3]),sha256=sha256(rgb[2*j].tobytes()).hexdigest()))
    rgb_start=first(front[:,3]==1,100)
    pair=first(ob[:,13]==1,20)
    camera_block=first(ob[:,11]==1,20)
    require(digest(TABLE)==PIN,'offline reference')
    estimate,=[v for v in read(TABLE) if v['site']==site and int(v['width'])==width and (not width or v['side']==side)]
    frozen=int(estimate['retained_ms'])
    result=dict(site=site,source=pins['source'],side=side,width=width,mode=row['provider'],
                first_watch_ms=phase,graph_hold_ms=hold['ms'],trigger=hold['early_phase'],
                person=int(hold['signal']['person']),occupied=int(hold['signal']['occupied']),
                near_ms=int(row['near_ms']),local_hold_ms=int(row['local_hold_ms']),
                first_red_ms=rgb_start,early_block_ms=camera_block,first_read_ms=pair,
                frozen_estimate_ms=frozen,stop_ms=clear_ms,entry_ms=onset,stop_margin_ms=metrics['body_lead_ms']-500,
                zone_ms=.5*int(zone[:-1].sum()),gap_mm=gap,**metrics,**shifted,
                zero_overlap=int(row['zero_overlap']),stopped500=int(row['stopped500']),
                qualified=int(row['qualified']),unknown=int(row['unknown']),stations=sum(s['approved'] for s in receipts),
                docked=int(row['docked']),complete=int(row['complete']),reason=row['reason'],
                collision=int(bool(doc['hit'])),restarts=int(row['restarts']),resume_ms=int(row['resume_ms']),
                frames=len(clock),steps=friction['steps'])
    samples=[]
    for i in range((a-1)*5,n):
        samples.append(dict(site=site,width=width,source=pins['source'],ms=20*i,graph=int(graph[i]),front=int(ob[i,13]),
            early=int(ob[i,12]),camera_block=int(ob[i,11]),enabled=int(ob[i,17]),blocked=int(ob[i,7]),
            command_xy=float(np.linalg.norm(cmd[i,:2])),yaw_command=float(cmd[i,2]),
            peak_xy=float(peak[i]),peak_spin=float(spin[i]),in_zone_ms=.5*int(zone[i*40:i*40+40].sum())))
    return result,samples,detail,[pins]


def summarize(out,items):
    def row(site,width,source='fresh'):
        v,=[r for r in items if r['site']==site and r['source']==source and r['width']==width]
        return v
    a=row('K632',0)
    b=row('K632',10)
    c=row('K632',18)
    d=row('K610',0,'archive')
    e=row('K610',12)
    require(sum(r['source']=='fresh' for r in items)==4,'run count')
    require(all(r['graph_hold_ms']==9400 and r['first_watch_ms']==9260 and not r['person'] and
                r['trigger']=='watch' and r['stop_ms']==10300 and r['entry_ms']==11858.5 and
                all(r[k+'_change_ms'] is None for k in ('command','plant','mit')) for r in (a,b,c)),'K632 timing')
    require(all(r['first_read_ms']>r['early_block_ms']>r['entry_ms'] for r in (b,c)),'K632 late frames')
    require(d['person'] and d['graph_hold_ms']==9380 and d['first_watch_ms']==9560,'K610 reference')
    data=dict(model='C05_v100',device=False,independent_validation=False,new_layouts=0,
           simulated=4,stored=2,roads=2,raw_steps=sum(r['steps'] for r in items if r['source']=='fresh'),
           frames=sum(r['frames'] for r in items if r['source']=='fresh'),
           new_completed=sum(r['complete'] for r in items if r['source']=='fresh'),
           new_qualified=sum(r['qualified'] for r in items if r['source']=='fresh'),
           new_stations=sum(r['stations'] for r in items if r['source']=='fresh'),
           min_stop_lead_ms=min(r['body_lead_ms'] for r in items),
           min_gap_mm=min(r['gap_mm'] for r in items),max_overlap_ms=max(r['body_overlap_ms'] for r in items),
           paired_632_same_motion=True,late_views=[(r['site'],r['width']) for r in items if r['early_block_ms']>r['entry_ms']])
    (out/'摘要.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    table='\n'.join('| '+str(r['site'])+' '+('原时序' if not r['width'] else ('左' if r['side']=='left' else '右')+str(r['width'])+' 列')+
        ' | {first_watch_ms} | {graph_hold_ms} | {early_block_ms} | {first_read_ms} | {stop_ms} | {entry_ms} | {body_lead_ms} | {qualified} |'.format(**r)
        for r in [d,e,a,b,c])
    message=f"""# 前摄局部冻结后，谁先让机身停稳

**K632 的前摄晚报没有引起整机晚停。** 两组右缘冻结中，广角深度先在 9260 ms 进入预警，调度器在 9400 ms 发出 HOLD，当时人形标记和近场占用均未置位。机身于 10300 ms 起满足静止条件，比首次进入监测区早 1558.5 ms，比本次 500 ms 筛查要求多 1058.5 ms。

## 同一场景的闭环时序

各列为仿真开始后的毫秒数，余量为入区时刻减静止起点。资格 1 指单次原有验收通过，0 保留复核。K610 原时序取历史档。K632 原时序从初态重跑，原轨迹、图像和评分表均与早期存档哈希相同。冻结组重新运行 MuJoCo、任务图、控制器与相机。

| 环境 | 广角预警 | 调度 HOLD | 图像提前告警 | 前摄成对读帧 | 静止起点 | 入区 | 余量 | 资格 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

K632 右缘 10 列与 18 列冻结后，前摄成对读帧比入区分别晚 {b['first_read_ms']-b['entry_ms']:.1f}、{c['first_read_ms']-c['entry_ms']:.1f} ms。更早的图像报警也已晚于入区。独立广角监视先发出预警，近场监视在 {b['near_ms']} ms 触发。三组的速度命令、16 轴 MIT、机身与关节状态在全程逐值相同。

K610 原记录先由前摄在 9380 ms 触发暂停。左侧 12 列冻结后，调度首次暂停推迟 {e['graph_hold_ms']-d['graph_hold_ms']} ms。当时广角阶段为 {e['trigger']}，前摄报警标志 {e['person']}，占用标志 {e['occupied']}。原轨迹固定读帧推算为 {e['frozen_estimate_ms']} ms，闭环实际为 {e['first_read_ms']} ms。复核资格仍按原规则执行，K610 原时序有三帧未知，保留原判。

## 停车覆盖与任务

本次新跑 4 次，完成 {data['new_completed']} 次、签收 {data['new_stations']} 站，原评分通过 {data['new_qualified']} 次。两张地图均为开发样本，调度入口为混合架构离线提案。原时序和各干预组的最小几何净距为 {data['min_gap_mm']:.2f} mm。以目标圆盘与机身矩形的平面间距衡量，目标进入监测区与发生实体接触分开计。机身运动与目标在区间内的最大重叠时长 {data['max_overlap_ms']:.1f} ms。

0.5 ms 逐步重算目标进入监测区和净距，逐 20 ms 周期检查机身平移峰值 ≤ 0.01 m/s、角速度峰值 ≤ 0.05 rad/s。静止起点取评分窗内最后一次超限周期结束时刻，复测至原参考时刻后 3980 ms。前摄位于 100 ms 网格，保留原始传输延迟。横穿开始前最后一帧的指定列在横穿期间保持不变，后摄和独立监视照常工作。仿真平台的红标与广角深度均为合成传感器，尚未验证共同故障、实际停车表现或真机部署。

[逐次记录](闭环.csv) · [指令与机身峰值](遥测.csv) · [前摄与接收时刻](图像.csv) · [来源哈希](来源.csv)
"""
    (out/'报告.md').write_text(message)


def generate(out,root):
    experiments=[('K632',0,False),('K610',0,False),('K632',0,True),('K632',10,True),('K632',18,True),('K610',12,True)]
    raw=[audit(s,w,root,f) for s,w,f in experiments]
    tables=[[r[0] for r in raw]]+[[d for r in raw for d in r[i]] for i in (1,2,3)]
    out.mkdir()
    for field,rows in zip(('闭环','遥测','图像','来源'),tables,strict=True):write(out/(field+'.csv'),rows)
    summarize(out,tables[0])
    print('MATCH closed',*[len(t) for t in tables])
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'试验')
