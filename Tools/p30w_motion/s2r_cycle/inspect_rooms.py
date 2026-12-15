"""Read-only v5 replay audit. No policy, simulator, Agent or robot imports."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def peaks(a, warm):
    check(warm.shape==(80,2) and np.all(warm>=0) and np.all(warm[-25:]<=[.01,.05]),'warmup')
    rates=np.c_[np.linalg.norm(a[:,7:9],axis=1),abs(a[:,12])]
    history=np.vstack([warm[-25:],rates])
    return np.lib.stride_tricks.sliding_window_view(history,25,axis=0)[::10].max(axis=2)


def panel(rgb):
    check(rgb.shape==(116,192,3),'image size')
    r,g,b=rgb.astype(int).transpose(2,0,1)
    red=((r-g>70)&(r-b>70)).sum()
    green=((g-r>70)&(g-b>35)).sum()
    check((red>300 and green<50) or (green>300 and red<50),'ambiguous image')
    return 'alarm' if red>300 else 'normal'


def receipt(r,aid,index,ms,values):
    check(r['id']==aid and r['index']==index and r['ms']==ms and r['accepted'],'receipt identity')
    check(np.allclose([r[k] for k in ('pos','ang','velocity','omega')],values,atol=1e-8,rtol=0),
          'receipt metrics')
    check(np.all(np.asarray(values)<=[.08,5.,.01,.05]),'arrival threshold')


def verify(folder,m,r):
    sid=m['id']
    with gzip.open(folder/(sid+'.json.gz')) as f:
        z=json.load(f)
    tasks=z['tasks']
    events=z['events']
    check(r==z['result']==read(folder/(sid+'.json')) and r['id']==sid,'batch mismatch')
    check(tasks==m['tasks'] and math.dist(tasks[-1][1],m['start'])<1e-10,'map route')
    with np.load(folder/(sid+'.npz'),allow_pickle=False) as archive:
        data=dict(archive)
    a,u,c,warm=(data[k] for k in ('plant','requested','command','warm_rates'))
    n=len(a)
    check(a.shape==(n,45) and len(set(data['axis']))==16 and data['mit'].shape==(n,16,6)
          and c.shape==u.shape==(n,3) and (len(events)-1)*10==n and n*.02==r['sim_s'],'clock/schema')
    check(all(np.isfinite(v).all() for k,v in data.items() if k!='axis'),'invalid value')
    for v in (c,u):
        check(np.max(np.linalg.norm(v[:,:2],axis=1))<=.20000001 and abs(v[:,2]).max()<=.650001,'command')
    prev=np.vstack([[0.,0.,0.],c[:-1]])
    cap=np.array([.02,.02,.04])
    check(np.allclose(c,prev+np.clip(u-prev,-cap,cap),rtol=0,atol=1e-12),'command ramp')
    w,x,y,q=a[:,3:7].T
    check(abs(w*w+x*x+y*y+q*q-1).max()<1e-7,'quaternion')
    yaw=np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q))
    tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    check(tilt.max()<45 and a[:,2].min()>=.25,'unstable')
    rates=peaks(a,warm)
    quiet=np.all(rates<=[.01,.05],axis=1)
    trigger=r['trigger_ms']
    j=trigger//20
    direction=np.array([math.cos(yaw[j-1]),math.sin(yaw[j-1])])
    person=direction*1.16+(np.arange(20,2201,20)[:,None]-1100)*.00085*np.array([-direction[1],direction[0]])
    offset=a[j:j+210,:2]-a[j-1,:2]
    gap=np.linalg.norm(person-offset[:110],axis=1).min()-.826
    check(gap>0 and abs(gap-r['min_person_gap_m'])<1e-8,'crossing gap')
    stop=resume=entry=active=clear=None
    idx=images=alarm=0
    arrived=[]
    for it,e in enumerate(events):
        t=200*it
        k=it*10
        station,goal,angle,inspect=tasks[idx]
        aid=f'{sid}-body:P30W:1:0:{idx}'
        status=e['status']
        check(t==e['ms'] and e['requested']==idx and e['stop']==quiet[it],'event time/stop')
        if k:
            em=math.dist(a[k-1,:2],goal)
            ed=abs(math.degrees(math.remainder(angle-yaw[k-1],math.tau)))
            check(abs(em-e['em'])<1e-8 and abs(ed-e['ed'])<1e-8,'event error')
            if entry is None and not inspect and math.hypot(*a[k-1,7:9])>.135 and em>.75:
                entry=t
        age=t-trigger
        truth=0<=age<2200
        hidden=600<=age<1000
        signal=e['signal']
        check(e['truth']==truth and signal['visible']==(not hidden) and signal['person']==(truth and not hidden),
              'crossing signal')
        if age>=0 and quiet[it] and stop is None:
            stop=age
        if age>=2200 and resume is None:
            if not signal['clearance_confirmed']:
                clear=None
            elif clear is None:
                clear=t
            if e['permit']:
                check(clear is not None and t-clear>=2000 and quiet[it] and 'RESUME' in e['effects'],'resume')
                resume=age-2200
        if 0<=age<4200:
            check(status=='HOLD' and 'STOP' in e['effects'],'hold')
        check(e['permit']==(status in ('ACCEPTED','RUNNING')),'permit')
        if not e['permit'] or inspect:
            check(not u[k:k+10].any(),'unauthorized request')
        check(e['done']==(status in ('STEP_DONE','COMPLETED')),'done')
        check(e['complete']==(it==len(events)-1)==(status=='COMPLETED'),'completion')
        if status=='ACCEPTED':
            skill='inspect' if inspect else 'return_home' if idx==len(tasks)-1 else 'navigate'
            check(active is None and quiet[it] and 'EXECUTE' in e['effects'] and e['action']['skill']==skill,'action')
            active=t
        if it:
            check(active is not None and e['action_id']==aid and t-active<30000,'active id/timeout')
        else:
            check(status=='QUEUED','queue')
        if e['done']:
            check(t-active>=1500 and not u[k-75:k].any(),'dwell')
            metrics=[em,ed,*rates[it]]
            receipt(z['feedback'][idx],aid,idx,t,metrics)
            arrived.append(metrics)
            if inspect:
                item=r['images'][images]
                filename=f'{sid}-{images+1}.png'
                capture=item['ms']//200
                check(station==images and item['file']==filename and item['station']==station+1 and
                      item['action_id']==aid and active<item['ms']==capture*200<=t and quiet[capture] and
                      events[capture]['em']<=.08 and events[capture]['ed']<=5.,'image context')
                with Image.open(folder/filename) as pic:
                    label=panel(np.array(pic.convert('RGB')))
                expected='alarm' if (int(sid[1:])+station)%4==0 else 'normal'
                check(label==expected==item['expected']==item['predicted'],'image result')
                images+=1
                alarm+=int(label=='alarm')
            idx+=1
            active=None
        check(e['index']==min(idx,len(tasks)-1),'cursor')
    check(entry==trigger and stop==r['stop_ms']<=2200 and resume==r['resume_after_clear_ms']>=2000,'stop/resume')
    stop_m=math.dist(a[j-1,:2],a[j+stop//20-1,:2])
    home=math.dist(a[-1,:2],m['start'])
    pm,am,vmax,wmax=np.max(arrived,axis=0)
    check(np.allclose([pm,am,stop_m,home],[r[k] for k in ('max_position','max_angle','stop_m','home_error')],
                      rtol=0,atol=1e-8),'summary values')
    check(idx==len(tasks)==r['actions']==len(z['feedback'])==r['accepted']==r['receipts']
          and images==len(r['images'])==r['checks']==3 and home<=.08 and quiet[-1] and r['passed']
          and r['complete'] and not r['refused'] and r['collision'] is None and r['trip_ms'] is None,'final')
    return dict(events=len(events),frames=n,receipts=idx,images=images,alarm=alarm,sim_s=n*.02,home_m=home,
                max_m=pm,max_deg=am,rate_m_s=vmax,omega_rad_s=wmax,stop_ms=stop,stop_m=stop_m,
                peak_hold_m=np.linalg.norm(offset,axis=1).max(),resume_ms=resume,gap_m=gap,tilt_deg=tilt.max())


def batch(base,aged):
    frozen=base/'验收证据/frozen.sha256'
    config=read(aged/'controller.json')
    originals=(base/'全身调度_v5',base/'新图复验/v5')
    check(config['frozen_sha256']==sha(frozen) and
          config['adapter_sha256']==sha(Path(__file__).with_name('rooms.py')) and
          [config[k] for k in ('joint_age_ms','imu_age_ms','actuator_hip_delay_ms','period_ms','guard_ms')]==
          [2,5,4,20,200],'adapter')
    for line in frozen.read_text().splitlines():
        digest,source=line.split(maxsplit=1)
        check(sha(source)==digest,'frozen source')
    check(read(originals[0]/'controller.json')==read(originals[1]/'controller.json')==
          dict(sha256=sha(Path(__file__).parents[1]/'patrol30/coupled.py'),crossing=True,settle='approach',
               period_ms=20,guard_ms=200,warmup_steps=80),'v5 controller')
    summaries={}
    evidence={str(frozen):sha(frozen)}
    names=[f'P{i:02}' for i in range(1,37)]
    for root,ids in zip((*originals,aged),(names[:30],names[30:],names)):
        items=read(root/'results.json')
        lookup={r['id']:r for r in items}
        check(len(items)==len(ids) and sorted(lookup)==ids,'scenario inventory')
        summaries[root]=lookup
        for file in ('controller.json','results.json'):
            evidence[str(root/file)]=sha(root/file)
    rows=[]
    for i,sid in enumerate(names):
        path=base/('调度验证_v1' if i<30 else '新图复验')/sid/'map.json'
        evidence[str(path)]=sha(path)
        m=read(path)
        check(m['id']==sid,'map')
        row=dict(id=sid,name=m['name'])
        prior=originals[int(i>=30)]
        for group,root in [('aged',aged),('v5',prior)]:
            try:
                row[group]=verify(root,m,summaries[root][sid])
            except Exception as exc:
                raise ValueError(f'{group} {sid}') from exc
            for part in ('.json','.json.gz','.npz','-1.png','-2.png','-3.png'):
                file=root/(sid+part)
                evidence[str(file)]=sha(file)
        row['same_images']=sum(evidence[str(aged/f'{sid}-{j}.png')]==evidence[str(prior/f'{sid}-{j}.png')]
                               for j in (1,2,3))
        rows.append(row)
    return rows,evidence


def summary(rows,group):
    sums=('events','frames','receipts','images','alarm','sim_s')
    mins=('gap_m','resume_ms')
    metrics={}
    for key in rows[0][group]:
        values=[r[group][key] for r in rows]
        metrics[key]=(sum if key in sums else min if key in mins else max)(values)
    return metrics


def main(base,aged,dest):
    rows,evidence=batch(base,aged)
    agg={k:summary(rows,k) for k in ('v5','aged')}
    digest=sha(Path(__file__))
    identical=sum(q['same_images'] for q in rows)
    flattened=[]
    for row in rows:
        flat={k:row[k] for k in ('id','name','same_images')}
        for k in row['aged']:
            flat['v5_'+k]=row['v5'][k]
            flat['aged_'+k]=row['aged'][k]
            flat['delta_'+k]=row['aged'][k]-row['v5'][k]
        flattened.append(flat)
    dest.mkdir(parents=True,exist_ok=False)
    table=dest/'按图对比.csv'
    with table.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flattened[0]))
        w.writeheader()
        w.writerows(flattened)
    with table.open(encoding='utf-8-sig') as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in flattened],'CSV readback')
    source=dest/'audit.json'
    doc=dict(inspector_sha256=digest,csv_sha256=sha(table),summary=agg,
             total_fields=['events','frames','receipts','images','alarm','sim_s'],
             min_fields=['gap_m','resume_ms'],other_fields='max',identical_images=identical,
             scope='paired synthetic maps, not independent field validation',maps=rows,input_sha256=evidence)
    with source.open('x') as f:
        json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False)
    check(read(source)==doc,'JSON readback')
    v,s=agg['v5'],agg['aged']
    def worst(key):
        q=max(rows,key=lambda row:row['aged'][key])
        return q['id']+' '+q['name']
    def counts(key):
        deltas=[r['delta_'+key] for r in flattened]
        return '、'.join(str(sum(f(d) for d in deltas)) for f in
                       (lambda d:d<-1e-9,lambda d:abs(d)<=1e-9,lambda d:d>1e-9))
    lines=['# 36 图全身巡检复核｜策略观测采样时差','',
           f'原版和加入关节 2 ms、IMU 5 ms 观测时差的版本在相同 36 张地图上均完成 36 场。新批次共核对 {s["events"]:,} 个调度事件、{s["frames"]:,} 个 20 ms 状态、{s["receipts"]} 条动作回执和 {s["images"]} 张合成图。每场均完成三次巡检并返回起点容差范围。','',
           '|指标|冻结 v5|加入观测时差|','|---|---:|---:|',
           f'|模拟总时长 s|{v["sim_s"]:.1f}|{s["sim_s"]:.1f}|']
    for label,key,scale in [('最大到位误差 cm','max_m',100),('最大朝向误差 °','max_deg',1),
                            ('最大返航误差 cm','home_m',100),('最长停稳时间 ms','stop_ms',1),
                            ('停稳时最大净位移 cm','stop_m',100),('等待期峰值位移 cm','peak_hold_m',100),
                            ('最短清空后等待 ms','resume_ms',1),('最小模拟人间距 cm','gap_m',100),
                            ('最大机身倾角 °','tilt_deg',1)]:
        lines.append(f'|{label}|{v[key]*scale:.3f}|{s[key]*scale:.3f}|')
    lines+=['',f'按图比较减小、不变、增大的场数，最大到位误差分别为 {counts("max_m")}，最大朝向误差分别为 {counts("max_deg")}。变化方向不一致。详见[逐图表](按图对比.csv)，差值为新批减原版。','',
            '## 需关注的边界','',
            f'- {worst("max_m")} 的到位误差最大，{worst("max_deg")} 的朝向误差最大。到位阈值为 8 cm 和 5°。',
            f'- 停稳条件要求最近 25 个 20 ms 样本线速度均 ≤ 0.01 m/s、角速度绝对值均 ≤ 0.05 rad/s。{worst("rate_m_s")} 的回执窗口最高线速度达到 {s["rate_m_s"]:.9f} m/s，余量很小。模拟人进入后要求 2.2 秒内停稳、清空确认后至少 2 秒才恢复。',
            f'- 直接读图重判 {s["alarm"]} 个红色告警和 {s["images"]-s["alarm"]} 个绿色正常面板。新旧同点有 {identical} 张图逐字节相同。图像是固定合成面板，未检验移动视角、现场识别或相机延迟。',
            '- 历史轨迹和调度均为离线仿真，导航使用仿真真值位姿。两批复用地图，不可作为跨环境独立验证。检查了指令斜率、禁行段目标归零、事件顺序、遮挡、回执和站点图像。初始预热只保存速度，首个事件位姿误差未独立重算。内部 0.5 ms 碰撞接触及 ONNX 观测缓存未逐子步归档，仅核对程序指纹、结果标志及已存 20 ms 状态。',
            '', '完整数据与输入校验见 [audit.json](audit.json)。']
    note=dest/'README.md'
    note.write_text('\n'.join(lines)+'\n')
    check(note.read_text().splitlines()==lines,'report readback')
    print(json.dumps(agg,ensure_ascii=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
