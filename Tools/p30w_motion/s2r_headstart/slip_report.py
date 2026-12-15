"""Summaries derived from the frozen simulation tables. No re-selection on D."""
from collections import Counter
from statistics import mean
import json,math
from s2r_isolation.factor import read,save,require
from .slip import TRAIN,TEST,ABORT,MODES,decide

LABEL=dict(zero='零初速',legacy='旧版三维中位数',mid='轮底中线',edge='四轮轮缘',low2='最低两轮',flat='水平双向')


def load(dest,name):
    records=read(dest/(name+'.csv'))
    tags=('session','trial','status','target','source','trace','snapshot','key','axis','unit','omit','mode','pair')
    for r in records:
        for k,v in r.items():
            if k in tags:continue
            if k=='admitted':r[k]=v=='True'
            elif k in ('signs','chosen','sign_match','rank','weak','n'):r[k]=int(v)
            elif v:r[k]=float(v)
            else:r[k]=None
    return records


def subset(rows,**kwargs):return [x for x in rows if all(x[k]==v for k,v in kwargs.items())]


def axes_summary(axes):
    names=list(dict.fromkeys(a['axis'] for a in axes))
    out=[]
    for s in ('C','D'):
        for mode in MODES:
            for name in names:
                a=subset(axes,session=s,mode=mode,axis=name)
                mean_axis=mean(r['rmse'] for r in a)
                base=mean(r['rmse'] for r in subset(axes,session=s,mode='zero',axis=name))
                q=max(a,key=lambda x:x['rmse'])
                out.append(dict(session=s,mode=mode,axis=name,unit=q['unit'],mean_rmse=mean_axis,
                                ratio=mean_axis/base,worst=q['rmse'],worst_key=q['key']))
    return out


def diagnostics(seeds,wheels,contact):
    rows=[]
    for q in seeds:
        tag=dict(key=q['key'],mode=q['mode'])
        cells=sorted(subset(wheels,**tag),key=lambda x:x['gap_mm'])
        w=subset(contact,**tag)
        # All bins are 100 ms, so vertical-force means weight RMS^2 exactly.
        net=sum(x['mean_N'] for x in w)
        def score(k):
            return math.sqrt(sum(x['mean_N']*x[k]**2 for x in w if x['mean_N'])/net) if net else None
        result=dict(**tag,session=q['session'],roll=score('roll'),side=score('side'),tangent=score('tangent'),
                    force_N=net/4,missing_bins=sum(not x['mean_N'] for x in w))
        if net:require(abs(result['roll']**2+result['side']**2-result['tangent']**2)<1.e-10,'RMS')
        if q['mode']=='low2':
            require(abs(q['front']-(cells[0]['predicted']+cells[1]['predicted'])/2)<1e-9,'pair')
        result.update(first=cells[0]['axis'],second=cells[1]['axis'],third=cells[2]['axis'],
                      second_gap=cells[1]['gap_mm'],third_gap=cells[2]['gap_mm'],second_third_mm=cells[2]['gap_mm']-cells[1]['gap_mm'],
                      pair_swap_delta=(cells[2]['predicted']-cells[1]['predicted'])/2)
        rows.append(result)
    return rows


def report(dest):
    choice=json.loads((dest/'冻结.json').read_text())['choice']
    rows,seeds,wheels,contact,axes,summary,sens=[load(dest,n) for n in ('回放','初速度','轮端','接触','关节','合计','敏感性')]
    by_axis=axes_summary(axes)
    diags=diagnostics(seeds,wheels,contact)
    save(dest/'分轴均值.csv',by_axis)
    save(dest/'滑速汇总.csv',diags)
    ag={(r['session'],r['mode']):r for r in summary}
    a,b,c=ag['C',choice],ag['D','zero'],ag['D',choice]
    selected_axis=subset(by_axis,session='D',mode=choice)
    flags=decide(a,b,c,[x['ratio'] for x in selected_axis])
    s={(x['key'],x['mode']):x for x in seeds}
    d={(x['key'],x['mode']):x for x in diags}
    u={(x['key'],x['mode']):x for x in rows}
    d_inputs=subset(seeds,session='D',mode=choice)
    all_inputs=subset(seeds,mode=choice)
    sens_choice=[x['mode'] for x in sens if x['chosen']]
    def ran(items,k):
        nums=[x[k] for x in items]
        return [min(nums),max(nums)]
    def box(items,k,n=3):return ' 至 '.join(f'{x:.{n}f}' for x in ran(items,k))
    worst=[]
    for (session,mode),item in ag.items():
        tag=dict(session=session,mode=mode)
        pulses=subset(rows,**tag)
        bad=max(pulses,key=lambda x:x['abs_deg'])
        axis=subset(by_axis,**tag)
        result=dict(**tag,key=bad['key'],abs_deg=bad['abs_deg'],
                    over_one='/'.join(x['key'] for x in pulses if x['abs_deg']>1.),
                    mismatch='/'.join(x['key'] for x in pulses if not x['sign_match']))
        for metric,unit in [('leg','rad'),('wheel','rad/s')]:
            r=max(subset(axis,unit=unit),key=lambda x:x['worst'])
            result.update({metric+'_key':r['worst_key'],metric+'_axis':r['axis'],metric:r['worst']})
        worst.append(result)
    save(dest/'最差.csv',worst)
    weak=sum(x['weak'] for x in all_inputs)
    result=dict(device='P30W-C0-HW0D3',independent=False,device_control=False,choice=choice,baseline='zero',
        lead=120,legacy='legacy',anchors=26,runs=len(rows),**flags,loo=dict(Counter(sens_choice[:-1])),
        drop_aborted=sens_choice[-1],ratio=ran(all_inputs,'ratio'),weak=weak,d_bound=ran(d_inputs,'bound'),
        worst_axis_change=max(selected_axis,key=lambda x:x['ratio']),aborted=ABORT,C=a,
        D={mode:dict(ag['D',mode],**subset(worst,session='D',mode=mode)[0]) for mode in MODES})
    # These explanations are specific to the present archive.
    require(choice=='low2' and a['admitted'] and a['score']>1 and not result['accept'] and
            all(ag['D',k]['abs_deg']>b['abs_deg'] for k in MODES[1:]) and weak==13
            and all(x==choice for x in sens_choice) and u['D9',choice]['err']>2 and u['D7',choice]['err']<-.5,
            'changed results, revisit interpretation')
    with (dest/'判定.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    line=['# 轮速能否补出回零前的机身平移初速度','',
          '**继续用零平移初速度作仿真对照。** 固定 120 ms 预热后，C 场四个新方案中排名最高的是按最低两轮估计前速。'
          f'其五项平均比值为 {a["score"]:.5f}，仍略高于基准 1。D 场余转平均绝对误差从 {b["abs_deg"]:.3f}° 升至 {c["abs_deg"]:.3f}°。'
          '零初速只是当前可复现的比较条件，实机当时的平移速度仍然未知。','',
          '## 哪些动作发生了变化','',
          '以指令转向为正，误差为仿真减实录。正前速沿机身朝向，单位 m/s。轮对按几何高度排序，FL、FR、RL、RR 分别为左前、右前、左后、右后。','',
          '| 动作 | 轮对 | 估计前速 | 实录余转 ° | 零初速误差 ° | 两轮误差 ° |',
          '|---|---|---:|---:|---:|---:|']
    for k in TEST:
        z=s[k,choice]
        old,new=u[k,'zero'],u[k,choice]
        line.append(f"| {k} | {z['pair']} | {z['front']:+.4f} | {old['measured']:.4f} | {old['err']:+.4f} | {new['err']:+.4f} |")
    line+=['','D7 对初速度最敏感。右前、左后轮分别给出约 −0.015、−0.553 m/s，取两者平均后明显欠转。'
           'D9 最低两轮的结果相互抵消，余转偏差依然超过 2°。'
           f'按四段各轴平均 RMSE 计算，上升最多的是 {result["worst_axis_change"]["axis"]}，增加 {(result["worst_axis_change"]["ratio"]-1)*100:.1f}%。','',
           '## 为什么难从轮速确定实际滑动','',
           f'四轮滚动方向接近平行。13 个初态的次奇异值与首奇异值之比只有 {box(all_inputs,"ratio",5)}，均低于预设的 0.1。'
           '这意味着侧向速度很难从滚动约束稳定求出。水平双向方案还额外假设轮子不侧滑。','',
           '假定四个最低轮缘同时接地，机身改变平移速度会给各轮材料点加上同一速度。任意两点水平速度差不会改变。'
           '因此最远两点的速度差模长除以二，是最大水平残差的下界。这个量衡量四轮共同无滑假设内部的矛盾。'
           '悬空轮、轮胎变形、模型几何和数据时差都会影响判断，不能把该下界当真机滑速。','',
           '| 动作 | 四轮前速估计极差 m/s | 最大残差下界 m/s | 第二轮高差 mm | 第二与第三轮高差 mm |',
           '|---|---:|---:|---:|---:|']
    for k in TEST:
        z,p=s[k,choice],d[k,choice]
        line.append(f"| {k} | {z['spread']:.4f} | {z['bound']:.4f} | {p['second_gap']:.3f} | {p['second_third_mm']:.3f} |")
    line+=['','第二轮高差相对最低轮。D9 的第二、第三轮预测高度只相差约 0.067 mm，不能据此确定实际承重轮。'
           '滑速汇总另列将第二轮换为第三轮时，初速度的算术变化 pair_swap_delta。只作事后几何敏感性说明，没有以该变化重跑或选型。','',
           '## 仿真中真正发生接触时','',
           '以下为实际模拟接触点相对地面的切向速度 RMS，单位 m/s。按每个求解步的竖直力加权，在保持后的 400 ms 内合并四轮。'
           '切向速度分解为滚动和侧向两部分。实机缺少同步地面测速或轮载真值。','',
           '| 动作 | 零初速切向 | 两轮切向 | 两轮滚动 | 两轮侧向 |','|---|---:|---:|---:|---:|']
    for k in TEST:
        p=d[k,choice]
        line.append(f"| {k} | {d[k,'zero']['tangent']:.5f} | {p['tangent']:.5f} | {p['roll']:.5f} | {p['side']:.5f} |")
    line+=['','## C 选型与 D 历史复核','',
           '共同保持前 120 ms，取最近且不晚于该时刻的 IMU，再取不晚于这包 IMU 的关节状态。'
           '以原机 URDF 和固定 SR9 模型算出各轮材料点速度。沿滚动方向令速度为零，各轮可以各自反推出一个前速。'
           '轮底中线和四轮轮缘法分别对四个结果取中位数。最低两轮只取几何上最低的两个轮缘结果，等权平均。'
           '水平双向法分别取轮缘给出的前向、侧向中位数。四种新方案竖直速度都为零。'
           '旧版三维方案按世界坐标各分量取四轮中线速度的负中位数。两项旧对照不参与新方案排序。','',
           '五项按段均值除以本场零初速均值，再等权平均。越小越好。余转是姿态投影陀螺积分的端点绝对误差均值，其余四项是逐段 RMSE 的均值。','',
           '| 场 | 估计方式 | 余转 ° | 腿位 rad | 轮速 rad/s | 倾角 ° | 陀螺 rad/s | 比值均值 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        line.append(f"| {r['session']} | {LABEL[r['mode']]} | {r['abs_deg']:.4f} | {r['leg']:.5f} | {r['wheel']:.5f} | "
                    f"{r['tilt']:.4f} | {r['gyro']:.5f} | {r['score']:.5f} |")
    line+=['','C 场 9 段逐次留一，以及去掉 C14、C15、C17、C18 四个已中止试次后，最低两轮仍在新方法中排名第一。'
           'C 的初筛入围允许单项上升不超过 10%，最终判定另要求平均比值小于 1。'
           '在 C 冻结之后才仿真 D，其余组只作描述。D 没有一种非零估计改善余转 MAE。','',
           '## 适用边界','',
           f'- 每段只初始化一次，初始 IMU 比指定时刻早 {box(rows,"lag_imu_ms")} ms，关节反馈又早 {box(rows,"lag_state_ms")} ms。'
           '不改姿态、关节、轮底高度、MIT 或权重。预热及计分只按板端时刻应用已发布的 MIT，髋轴延迟 4 ms、其余 0 ms 为固定假设，PD 使用模拟反馈。',
           f'- H 是从历史记录确定的四轮共同进入持续零速保持的时刻。IMU 首帧晚于 H {box(rows,"offset_ms")} ms，'
           f'共 81 帧，跨度 {box(rows,"span_ms")} ms。关节按 [H,H+400 ms) 的 200 包比较。仿真取最近既往值，差值低于 0.5 ms。没有测得独立电机时延。',
           '- C 和 D 均为已经用于开发的同机历史数据。固定初态和同 MIT 对照无法代替整场自主闭环、独立外部位姿或真机验证。'
           '下一次校验宜同时测量机身平移、航向和各轮承重状态，优先复核 D7、D9 同方向的转向与回零。','',
           '[试验规则](../plan.md) · [冻结](冻结.json) · [选型](选型.csv) · [敏感性](敏感性.csv) · [合计](合计.csv) · [判定](判定.json)','',
           '[初速度](初速度.csv) · [轮端](轮端.csv) · [仿真接触](接触.csv) · [滑速汇总](滑速汇总.csv) · [回放](回放.csv) · [转角](转角.csv) · [关节](关节.csv) · [分轴均值](分轴均值.csv) · [最差](最差.csv)']
    with (dest/'报告.md').open('x') as f:f.write('\n'.join(line)+'\n')
