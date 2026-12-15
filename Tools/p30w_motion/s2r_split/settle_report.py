"""Summarize a locked trial. The later grid is descriptive and cannot change selection."""
from collections import Counter
import json
from statistics import mean
from s2r_isolation.factor import read,save,require
from .settle import BASE,GRID,TRAIN,TEST,ABORT,METRICS,decision

def subset(rows,**fields):
    return [x for x in rows if all(x[k]==v for k,v in fields.items())]


def load(dest,name):
    records=read(dest/(name+'.csv'))
    for r in records:
        for k,v in r.items():
            if k in ('session','trial','status','target','source','trace','key','axis','unit','omit'):continue
            if k=='admitted':r[k]=v=='True'
            elif k in ('lead','signs','chosen','sign_match','lo_ms'):r[k]=int(v)
            else:r[k]=float(v)
    return records


def argmax(rows,field):
    return max(rows,key=lambda x:x[field])


def group(items):
    values={}
    for x in items:
        values.setdefault(x['axis'],[]).append(x)
    return values


def summaries(records,axes,force):
    worst,by_axis=[],[]
    for s,keys in [('C',TRAIN),('D',TEST)]:
        first=group(subset(axes,session=s,lead=BASE))
        for lead in GRID:
            tag=dict(session=s,lead=lead)
            seg=subset(records,**tag)
            details=subset(axes,**tag)
            contact=subset(force,**tag,lo_ms=0)
            require([x['key'] for x in seg]==list(keys) and len(details)==16*len(keys),'scope')
            for name,x in group(details).items():
                avg=mean(a['rmse'] for a in x)
                ref=mean(a['rmse'] for a in first[name])
                peak=argmax(x,'rmse')
                by_axis.append(dict(**tag,axis=name,unit=x[0]['unit'],mean_rmse=avg,
                     ratio=avg/ref,worst=peak['rmse'],key=peak['key']))
            out=dict(**tag,worst_key=argmax(seg,'abs_deg')['key'],
                     over_one='/'.join(x['key'] for x in seg if x['abs_deg']>1.),
                     reversed='/'.join(x['key'] for x in seg if not x['sign_match']),
                     early_four_ms=mean(x['four_ms'] for x in contact),
                     early_rear_low_ms=mean(x['rear_low_ms'] for x in contact),
                     early_mean_peak_N=mean(x['peak_N'] for x in contact),
                     late_four_ms=mean(x['late_four_ms'] for x in seg))
            for label,unit in [('leg','rad'),('wheel','rad/s')]:
                z=argmax(subset(details,unit=unit),'rmse')
                out[label+'_key']=z['key']
                out[label+'_axis']=z['axis']
                out[label+'_worst']=z['rmse']
            worst.append(out)
    return worst,by_axis


def report(dest):
    choice=json.loads((dest/'冻结.json').read_text())['choice']
    records,axes,forces,totals,sensitivity=[load(dest,n) for n in ('回放','关节','轮载','合计','敏感性')]
    worst,axis=summaries(records,axes,forces)
    save(dest/'分轴均值.csv',axis)
    save(dest/'最差.csv',worst)
    at={(x['session'],x['lead']):x for x in totals}
    worst_at={(x['session'],x['lead']):x for x in worst}
    c,base,d=at['C',choice],at['D',BASE],at['D',choice]
    ratios=subset(axis,session='D',lead=choice)
    flags=decision(c,base,d,[x['ratio'] for x in ratios])
    fallback=[x['lead'] for x in sensitivity if x['chosen']]
    max_ratio=argmax(ratios,'ratio')
    dbase=worst_at['D',BASE]
    # The interpretation is specific to this version of the locked input and rules.
    require(choice==80 and not c['admitted'] and not flags['accept'] and
            all(not at['C',t]['admitted'] for t in GRID if t!=BASE) and dbase['over_one']=='D9',
            'stop and update the interpretation')
    by={(r['key'],r['lead']):r for r in records}
    require(by['D9',120]['err']>2 and by['D9',160]['err']<-1 and worst_at['D',320]['reversed']=='D8/D10',
            'check the turn directions')
    result=dict(device='P30W-C0-HW0D3',device_control=False,independent=False,baseline=BASE,choice=choice,
        admitted=c['admitted'],**flags,loo=dict(sorted(Counter(fallback[:-1]).items())),drop_aborted=fallback[-1],
        worst_axis_change=max_ratio,anchors=26,cohorts=dict(C=len(TRAIN),D=len(TEST)),runs=len(records),
        D={t:{**at['D',t],**worst_at['D',t]} for t in GRID},aborted=ABORT,
        direction_120=[x['key'] for x in records if x['lead']==BASE and not x['sign_match']])
    with (dest/'判定.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False,ensure_ascii=False)
    def box(k):
        a=[x[k] for x in records]
        return f'{min(a):.3f} 至 {max(a):.3f}'
    line=['# 把模拟轮子提前放到地上，余转能更准吗','',
          '**保留 120 ms 作为这批实录的比较基准。** C 场六个新档都没有达到预设标准。'
          f'按预案取 {choice} ms 作反例，D 场腿位 RMSE 虽从 {base["leg"]:.4f} 降到 {d["leg"]:.4f} rad，'
          f'余转平均绝对误差却从 {base["abs_deg"]:.3f}° 升到 {d["abs_deg"]:.3f}°。'
          '即便沿用 120 ms，D9 单段还会多转 2.065°，不能据此承诺 ±1°。','',
          '## 接触冲击减小，转角偏差依然存在','',
          '每段用同一份实录 MIT 做 8 次回放。仅改变取初态的时机，平移速度设零，最低轮缘刚好触地。'
          'H 表示实录四轮都进入持续零速保持的时刻。横向比较 H 后最初 100 ms，先逐段统计再等权平均。'
          '四轮支撑指每轮竖直力均达到 10 N，后轮低载指两个后轮各自均低于 10 N。'
          '峰值为每段四个轮轴中最大的单轮竖直力，再对各段取均值。全部为仿真诊断量。','',
          '| D 场预热 ms | 四轮支撑 ms | 后轮低载 ms | 峰值 N | 余转 MAE ° | 最差段 | 误差超 1° |',
          '|---:|---:|---:|---:|---:|---|---|']
    for t in GRID:
        x=worst_at['D',t]
        y=at['D',t]
        line.append(f"| {t} | {x['early_four_ms']:.2f} | {x['early_rear_low_ms']:.2f} | {x['early_mean_peak_N']:.1f} | "
                    f"{y['abs_deg']:.3f} | {x['worst_key']} {y['worst']:.3f}° | {x['over_one'] or '无'} |")
    line+=['','从 H 附近才开始仿真时，四轮并未立即同时承载。提前 120 ms 后，支撑时间增加，单轮峰值也下降。'
           '但提前 40 ms 就消除了这四段在首 100 ms 的双后轮低载，余转误差反而增加。'
           '提前量同时改变初始关节状态、轮底高差及其后的控制历史，无法仅凭这组比较把误差归因于接触。','',
           '## 先选型，后看复验','',
           'C 的 9 个动作各一票，五项指标分别除以 120 ms 的同项均值再等权平均。'
           '入围条件为每项相对上升不超过 10%、方向一致段数不低于基准、倾角误差峰值不超过 15°。'
           '0 ms 仅作诊断。先写入 C 的选择表、排序和指纹，再跑 D 的 4 段。下表的比值只在同一场内比较。'
           'D 的其余档位保留为描述，未据此重选。余转用方向归一后的角速度投影积分，其他四项是 RMSE。','',
           '| 场次 | 预热 ms | 余转 MAE ° | 腿位 rad | 轮速 rad/s | 倾角 ° | 陀螺 rad/s | 方向一致 | 比值均值 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in totals:
        line.append(f"| {x['session']} | {x['lead']} | {x['abs_deg']:.4f} | {x['leg']:.5f} | {x['wheel']:.5f} | "
                    f"{x['tilt']:.4f} | {x['gyro']:.5f} | {x['signs']}/{int(x['count'])} | {x['score']:.4f} |")
    q=at['D',160]
    line+=['',f'按预案，C 未入围时只取排序最高的新档作反例。{choice} ms 的余转 MAE 比 C 基准高 {(c["abs_deg"]/at["C",BASE]["abs_deg"]-1)*100:.1f}%。'
           f'逐次去掉 C 的一段，9 次中 {fallback[:-1].count(choice)} 次仍排该档第一。去掉四段中止记录后排序第一变为 {fallback[-1]} ms。'
           '这反映了有限样本下的选择敏感性。','',
           f'D 场 160 ms 相比基准，余转 MAE 仅少 {base["abs_deg"]-q["abs_deg"]:.5f}°，'
           f'腿位 RMSE 却上升 {(q["leg"]/base["leg"]-1)*100:.1f}%。D9 从过转变为欠转。'
           '更长的 320 ms 对 D8、D10 还给出了相反的余转方向。不能按每段最有利的档位回填。','',
           '## 逐段与最差轴','',
           '角度均以原转向为正。下表为陀螺航向投影积分值，误差为仿真减实录。','',
           '| D 场动作 | 实录 ° | 80 ms 误差 ° | 120 ms 误差 ° | 160 ms 误差 ° |',
           '|---|---:|---:|---:|---:|']
    for k in TEST:
        line.append(f"| {k} | {by[k,120]['measured']:.3f} | {by[k,80]['err']:+.3f} | {by[k,120]['err']:+.3f} | {by[k,160]['err']:+.3f} |")
    line+=['','分别取单段单轴 RMSE 最大值，腿位和轮速分开比较。','',
           '| 场次 | 预热 ms | 最差腿轴及动作 | RMSE rad | 最差轮轴及动作 | RMSE rad/s |',
           '|---|---:|---|---:|---|---:|']
    for s in ('C','D'):
        for t in (0,choice,BASE,160):
            z=worst_at[s,t]
            line.append(f"| {s} | {t} | {z['leg_key']} {z['leg_axis']} | {z['leg_worst']:.4f} | "
                        f"{z['wheel_key']} {z['wheel_axis']} | {z['wheel_worst']:.4f} |")
    line+=['',f'按每轴在 D 四段的平均 RMSE 计算，{choice} ms 相对基准上升最多的是 {max_ratio["axis"]}，'
           f'增幅为 {(max_ratio["ratio"]-1)*100:.2f}%。转角终点和角速度轨迹使用不同的指标。'
           '方向一致仅表示仿真余转与实测符号相同，实测本身也可能出现回弹。','',
           '## 时标和使用边界','',
           f'- 选取不晚于 H 减预热时长的 IMU，实际早 {box("lag_imu_ms")} ms。配对关节状态又早 {box("lag_state_ms")} ms。'
           '只初始化一次。其后只取届时已发布的 MIT，PD 使用模拟反馈。髋 4 ms、其余 0 ms 是历史应用假设。',
           f'- 每次按 H 至 H+400 ms 的左闭右开区间取 200 组关节反馈。IMU 的首帧晚于 H {box("offset_ms")} ms，'
           f'81 帧跨 {box("span_ms")} ms。仿真取最近既往值，相差小于 0.5 ms。这些配对差值无法测定真实电机时延。',
           '- 只比较同一台 P30W-C0-HW0D3 的历史 C、D 记录。C14、C15、C17、C18 的原动作均已中止，仍保留有完整信号的片段。'
           '缺失共同保持、缺包、关节故障、镜像冲突或时间不足的片段不适用。C 与 D 均已做过开发，D 是本轮选型之外的历史复核。',
           '- 共同保持起点由整段历史回看确定。初态和 MIT 应用均按既往时间取值。实录 MIT 本身包含原机控制器当时的反馈作用。'
           '这项回放不能验证长时闭环、实际接触力、在线检测、绝对航向、全速或新场景表现。未改权重和设备。','',
           '[试验预设](../plan.md) · [选择表](选型.csv) · [冻结](冻结.json) · [敏感性](敏感性.csv) · [合计](合计.csv) · [判定](判定.json)',
           '', '[回放](回放.csv) · [逐段关节](关节.csv) · [分轴均值](分轴均值.csv) · [最差](最差.csv) · [轮载](轮载.csv) · [转角](转角.csv)']
    with (dest/'报告.md').open('x') as f:f.write('\n'.join(line)+'\n')
