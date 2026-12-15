"""Offline, conditional check of prefix reconstruction and wheel feedforward cadence."""
import json, sys, csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s2r_coasting import brake_sim as base
from . import past
from .past import reconstruct, prior, clock, MS, require, PHASE, LAG_US, HERE


def wheel(previous,anchor,position,packet):
    require(all(v.shape==(4,) and np.isfinite(v).all() for v in (previous,anchor,position,packet)),'wheel vector')
    predicted=(anchor-position)*prior.CFG['cutoff_kp']
    return dict(changed=int(not np.array_equal(packet,previous)),
                held_peak=float(np.max(abs(previous-packet))),
                current_peak=float(np.max(abs(predicted-packet))))


def ledger(key,raw,args,p):
    t=raw['raw_target_send_ns']
    start=p['start_ns']
    end=int(args['t'][-1])+20*MS
    a,b=t.searchsorted([start,end])
    require(b-a==10*len(args['t']),'incomplete clock')
    order=[list(raw['joint_names']).index(n) for n in p['names']]
    y=raw['raw_target'][a-10:b][:,order]
    stamps=t[a-10:b]
    on=prior.ticks(y)
    require(on[0]==10 and np.all(on%5==0) and max(np.diff(stamps))<=4*MS,'MIT schedule')
    require(np.all(y.reshape(-1,5,16,7)[:,:,:,:6]==y[::5,None,:,:6]),'off-clock change')
    modes=y[:,12,4]
    require(np.isin(modes,[3.,5.]).all() and np.all(y[:,12:,4]==modes[:,None]),'wheel modes')
    ix=np.arange(10,len(y),5)
    fire=np.isin(ix,on)
    at=stamps[ix]
    require(max(abs(at-(start+PHASE+np.arange(len(ix))*10*MS)))<2*MS,'tick phase')
    jt=raw['send_ns']
    ji=prior.prior(jt,at,0,4*MS)
    pos=raw['q'][ji][:,order[12:]]
    anchor=p['anchor']
    history=p['fire_ns']
    block=0
    rows=[]
    for j,k in enumerate(ix):
        if j:
            require(fire[j]==(not fire[j-1] or modes[k]!=modes[k-5]),'cadence')
        if modes[k]!=5:continue
        if modes[k-5]!=5:
            require(fire[j] and not y[k,12:,2].any(),'hold entry')
            # A new anchor comes only from this entry observation, never its later labels.
            anchor=pos[j].copy()
            history=int(at[j])
            block+=1
            continue
        old=y[k-5,12:,2]
        measured=y[k,12:,2]
        r=dict(series=key,block=block,target_ns=int(at[j]),anchor_ns=history,joint_ns=int(jt[ji[j]]),
               age_ms=float((at[j]-jt[ji[j]])/MS),policy=int(fire[j]),
               **wheel(old,anchor,pos[j],measured))
        for axis,name in enumerate(p['names'][12:]):
            for field,value in [('anchor',anchor),('q',pos[j]),('last',old),('actual',measured)]:
                r[name[:2]+'_'+field]=float(value[axis])
        rows.append(r)
    return rows


def check_first(key,raw,args,p):
    """Condition on post-cut joint data only here. No updates to p or to any free rollout."""
    t=raw['raw_target_send_ns']
    j=t.searchsorted(p['start_ns'])
    tt=t[j]
    order=[list(raw['joint_names']).index(n) for n in p['names']]
    packet=raw['raw_target'][j,order,:6]
    require(np.all(packet[12:,4]==5) and abs(tt-p['start_ns']-PHASE)<MS,'first tick')
    tx=raw['send_ns']
    ti=raw['raw_imu_send_ns']
    a=int(prior.prior(tx,tt,0,6*MS))
    b=int(prior.prior(ti,tt,1,16*MS))
    imu=raw['raw_imu'][b:b+1]
    gravity=past._gravity(imu)[0]
    ticks=p['start_ns']+PHASE+np.arange(-300,1)*10*MS
    u=clock.full_request(args['cmd'],ticks,LAG_US)
    with patch.object(clock,'WORK',HERE):
        cmd=clock.smooth(u,True)[-1]
    require(np.sum(cmd**2)<=prior.CFG['cutoff_value'],'first mode')
    d=prior.Driver('zero').stand
    row=dict(series=key,target_ns=int(tt),joint_ns=int(tx[a]),imu_ns=int(ti[b]),
             first_cmd_x=cmd[0],first_cmd_y=cmd[1],first_cmd_yaw=cmd[2])
    for label,zero in [('shaped',False),('zero',True)]:
        predicted=past._replay(d,p,zero)
        if not zero:
            np.testing.assert_array_equal(predicted,p['predicted'])
            np.testing.assert_array_equal(d._history,p['history'])
        first=d.step(imu[0,3:6],gravity,raw['q'][a,order[:12]],raw['dq'][a,order[:12]],
                     np.zeros(3) if zero else cmd,previous=p['action'])
        for event,err in [('last',predicted[-1]-p['mit'][:12,0]),('first',first[:,0]-packet[:12,0])]:
            row[f'{label}_{event}_peak']=max(abs(err))
            row[f'{label}_{event}_rmse']=float(np.sqrt(np.mean(err**2)))
    return row


def count(rows,label):
    between=[r for r in rows if not r['policy']]
    return dict(series=label,hold=len(rows),policy=len(rows)-len(between),between=len(between),
         changed=sum(r['changed'] for r in rows),independent=sum(r['changed'] for r in between),
         peak_held_between=max(r['held_peak'] for r in between),
         peak_latest=max(r['current_peak'] for r in rows),
         exact=sum(int(r['current_peak']==0) for r in rows))


def save_csv(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)


def run(out):
    out.mkdir()
    totals=[];timeline=[];observations=[];residuals=[];targets=[];ledger_all=[]
    known={}
    keys=[]
    for group in (base.DEV,base.CHECK):
        for key,raw,args,mode in base.read(group):
            p=reconstruct(raw,args)
            keys.append(key)
            timeline.append(dict(series=key,start_ns=p['start_ns'],fire_ns=p['fire_ns'],mit_ns=p['mit_ns'],
              command_ns=p['cmd_ns'],mit_age_ms=(p['start_ns']-p['mit_ns'])/MS,phase=mode,
              history_frames=len(p['history']),mode='stand',source_sha256=base.PINS[
                base.D/'备份/全场母源.npz' if group==base.CHECK else base.INPUT/(base.FILES[key]+'.npz')]))
            for j,name in enumerate(p['names']):
                v=p['mit'][j]
                targets.append(dict(series=key,axis=name,order_id=j,q=v[0],dq=v[1],ff=v[2],kp=v[3],kd=v[4],limit=v[5],
                      previous=p['action'][j] if j<12 else '',anchor=p['anchor'][j-12] if j>=12 else ''))
            for j,t in enumerate(p['fire']):
                rec=dict(series=key,frame=j-5,policy_ns=t,joint_ns=p['joint'][j],imu_ns=p['imu'][j])
                rec.update({f'vae_{i}':v for i,v in enumerate(p['history'][j])})
                observations.append(rec)
            residuals.append(check_first(key,raw,args,p))
            rows=ledger(key,raw,args,p)
            for r in rows:
                prior_row=known.get(r['target_ns'])
                if prior_row:
                    require(all(r[k]==v for k,v in prior_row.items()
                                if k not in ('series','anchor_ns','block','repeat')),'overlap inconsistent')
                r['repeat']=int(bool(prior_row))
                if not prior_row:known[r['target_ns']]=r
            ledger_all.extend(rows)
            totals.append(count(rows,key))
    totals.append(count(list(known.values()),'unique'))
    tables={'前拍':timeline,'十六轴':targets,'前史':observations,'条件误差':residuals,
            '轮端前馈':ledger_all,'计数':totals}
    for name,rows in tables.items():save_csv(out,name,rows)
    write_report(out,totals,residuals,len(ledger_all)-len(known))
    record=dict(inputs=keys,shapes={k:len(v) for k,v in tables.items()},models=prior.HASHES,
              settings=dict(guard_us=LAG_US,phase_ns=PHASE,imu_skip=1,state_skip=0,policy_ms=20,hold_ms=10),
              sources={str(f.relative_to(clock.ROOT)):base.sha(f) for f in (
                  Path(past.__file__),Path(__file__),Path(base.__file__),Path(clock.__file__),
                  Path(prior.__file__),clock.BRIDGE,clock.ROOT/'unit_tests/task_p30w_sim_real/interactive/policy_input.py',
                  HERE/'plan.md')},shared_ruckig=base.sha(clock.LIB),read_receipt=base.LOCK,
              files={f.name:base.sha(f) for f in sorted(out.iterdir())})
    with (out/'回执.json').open('x') as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(record['shapes'],totals[-1])


def write_report(out,totals,residuals,overlap):
    all_rows=totals[-1]
    lines=['# P30W 的前动作与轮端前馈',
        '',
        f"同一站立段内，{all_rows['between']:,} 个没有腿目标更新的中间拍中，"
        f"{all_rows['independent']} 个出现了独立轮端前馈变化，全部来自 D 场。"
        f"保持上一拍前馈的最大差为 {all_rows['peak_held_between']:.6f} N·m。"
        f"使用本拍以前最后一包轮位和固定锚点重算，{all_rows['exact']:,}/{all_rows['hold']:,} 个不重复站立拍四轮全都一致。"
        '这是实测输入下的指令复核。自由运行时轮位本身仍会偏离，不能据此判断停车误差会降低。',
        '',
        '## 前动作恢复',
        '',
        '输入是 P30W-C0-HW0D3 历史短转 C 和双向长转 D，沿用原档案的板端时钟。C 场四条均保留原中止标签。'
        '起点为既有 SR9 评分网格首帧。重建函数只使用严格早于该时刻的包。六段都处在站立状态，'
        '最后一包 MIT 距起点约 0.5 ms，最后一次腿目标变化距起点约 18.5 ms。'
        '按原网络轴序重排后，用末包腿目标减默认关节角再除以 0.25，得到 12 个前动作。'
        '用五个策略拍的最近关节包、倒数第二包 IMU、各次前动作和已平滑的速度生成 5 × 45 的历史观测。'
        '这套取样规则沿用原对照，未读取板内历史和实际使用的传感器序号。',
        '',
        '对照固定使用实测前动作、关节和 IMU。保留速度历史时，按此前 3 秒 SE2、1450 µs 截止和 10 ms 时钟重建同步 Ruckig 过渡。'
        '清零对照将网络观测中的速度指令设零，其他输入不变。下表是每拍 12 个腿目标的最大绝对误差，单位为 rad。'
        '首拍在起点后约 1.5 ms，取实际发包前的反馈单独复核，未反向写入初始状态。',
        '',
        '|段|末拍清零|末拍保留|首拍清零|首拍保留|',
        '|---|---:|---:|---:|---:|']
    for row in residuals:
        lines.append(f"|{row['series']}|{row['zero_last_peak']:.8f}|{row['shaped_last_peak']:.8f}|"
                     f"{row['zero_first_peak']:.8f}|{row['shaped_first_peak']:.8f}|")
    d1=next(x for x in residuals if x['series']=='D1')
    lines.extend(['',
        f"D1 刚结束上一次平移。首拍估计前后速度 {d1['first_cmd_x']:.4f} m/s、横向速度 {d1['first_cmd_y']:.4f} m/s。"
        '即便此时手柄已回零，平滑器仍可能有残余。其余五段这组对照相同。'
        '整机 SR9 原本已带速度平滑，所以这里的清零差值不能算作相对 SR9 的实测收益。',
        '',
        '[起点时码与输入摘要](前拍.csv) · [16 轴前一包和锚点](十六轴.csv) · [五帧历史](前史.csv) · [条件重算](条件误差.csv)',
        '',
        '## 轮端前馈时钟',
        '',
        '每段统计范围从评分首帧到末帧加 20 ms，右端不含。逐包检查心跳、5 个 MIT 包一组的 10 ms 节拍、'
        '模式变化和腿目标更新。仅保留相邻两拍轮端 kd 都为 5 的站立拍。'
        '进入站立的第一拍以此前最近轮位定锚，验证该拍前馈为零，不计入比较。'
        '片段开场已站立时，从开场前最后五个策略拍的轮位加前馈反推锚点，并要求五次一致。'
        '静止保持增益为 1 N·m/rad，预测前馈为增益乘锚点角减当前角的差。'
        '中间拍指两次策略更新之间仍处于站立且腿目标未变化的一拍。',
        '',
        '|段|连续站立拍|其中中间拍|前馈改变的中间拍|中间拍保持误差峰值 N·m|本拍复算峰值 N·m|',
        '|---|---:|---:|---:|---:|---:|'])
    for row in totals:
        name='按板时去重' if row['series']=='unique' else row['series']
        lines.append(f"|{name}|{row['hold']}|{row['between']}|{row['independent']}|"
                     f"{row['peak_held_between']:.6f}|{row['peak_latest']:.6f}|")
    lines.extend(['',
        f"D1 结尾和 D2 起点约有 160 ms 重叠。逐拍表保留全部分窗记录，后遇到的 {overlap} 个相同板端时刻标为 repeat=1，"
        '已核对重叠处的传感器时刻、四轮观测、锚值和指令都相同。C 场轮角贴近读数端点，静止前馈没有变化，无法分辨更新频率。'
        'D 场存在可辨识变化，支持在站立时另行测试 10 ms 轮端刷新。此结论不代表机械转矩或驱动器时延已经验证。',
        '',
        '[逐拍前馈](轮端前馈.csv) · [计数](计数.csv) · [版本与摘要](回执.json)',
        '',
        '仅使用本机已存资料和冻结 ONNX。在当前工作树根执行 '
        '`bash unit_tests/task_p30w_s2r_prefix/past/replay.sh verify` 可从原件复算。'])
    with (out/'报告.md').open('x') as f:f.write('\n'.join(lines)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
