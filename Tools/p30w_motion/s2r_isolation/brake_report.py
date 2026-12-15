"""Frozen B3 acceptance and offline-only human-readable evidence."""
from .brake import GRID,BASE,METRICS,screen
import csv,json
import numpy as np


def accept(entry,old,new,e0,e1,a0,a1):
    def vec(v,n):
        x=np.asarray(v,float)
        if x.shape!=(n,) or not np.isfinite(x).all():raise ValueError('incomplete score')
        return abs(x)
    x0,x1=vec(e0,4),vec(e1,4)
    y0,y1=vec(a0,16),vec(a1,16)
    for row in old,new:
        vec([row[k] for k in (*METRICS,'end_deg','peak')],len(METRICS)+2)
    return bool(entry and screen(old,new) and abs(new['end_deg'])<=abs(old['end_deg']) and
                all(x1<=x0) and all(x1.reshape(2,2).mean(1)<x0.reshape(2,2).mean(1)) and all(y1<=1.1*y0))


def report(dest):
    def load(name):
        with (dest/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    def vector(rows,key):
        return np.array([float(x[key]) for x in rows])
    def subset(rows,k):
        return [x for x in rows if x['arm']==k]
    lock=json.loads((dest/'冻结.json').read_text())
    src=json.loads((dest/'来源.json').read_text())
    chosen=lock['chosen']
    arms=(BASE,chosen)
    selected,=subset(load('标定'),chosen)
    stats=[{k:float(r[k]) for k in (*METRICS,'peak','end_deg','rate','yaw_peak')} for r in load('连续')]
    axes=[x for x in load('逐轴') if x['clip']=='D12']
    x0,x1=(vector(subset(axes,k),'rmse') for k in arms)
    records=load('回零')
    old,new=(subset(records,k) for k in arms)
    y0,y1=vector(old,'bias'),vector(new,'bias')
    ok=accept(selected['admit']=='True',*stats,y0,y1,x0,x1)
    pair=load('同指令')
    ma=np.array([abs(x).reshape(2,2).mean(1) for x in (y0,y1)])
    j,g=GRID[chosen]
    gains=(x1/x0-1)*100
    w=np.argmax(gains)
    totals=[[sum(vector(rows,k)) for k in ('bias','total_reset')] for rows in (old,new)]
    # Conclusions below are specific to this locked historical recording.
    if (chosen!='J00_g070' or ok or not all(abs(y1[:2])<abs(y0[:2]))
            or not all(abs(y1[2:])>abs(y0[2:])) or abs(stats[1]['end_deg'])>=abs(stats[0]['end_deg'])):
        raise ValueError('evidence changed, reevaluate report')
    out=['# P30W 回零后还转多少', '',
        '**保留 SR9。** '+('候选只进入新场次验证。' if ok else '候选未通过预设复验。')+
        f'前两段共同保持期的余转绝对误差均值由 {ma[0,0]:.3f}° 降至 {ma[1,0]:.3f}°，后两段却由 {ma[0,1]:.3f}° 增至 {ma[1,1]:.3f}°。'
        '两段后测各自都变差。全程末角更接近实录，不能说明制动参数拟合正确。','',
        '## 固定条件和分段结果','',
        f'在同一台 P30W-C0-HW0D3 的 D12 长转记录上，以原机 URDF、SR9 和固定权重执行 52.22 秒 CPU MuJoCo 仿真。'
        f'前 24.54 秒只比较 D7、D8，在 12 组中选出折算惯量增量 {j:g} kg·m²、保持模式输出倍率 {g:.2f}。'
        '冻结后只跑原版与这一组。D9、D10 用于同场后段复核，沿用前段积累的状态。旧数据已做开发，不具有独立场次效力。','',
        '余转取四个轮轴共同保持后至下次非零指令前或记录结束的最后一帧 IMU。边界沿用上次锁定的板端采样。'
        '角度单位为度，误差为仿真减实录，左转为正。全回零从高层速度指令回零前最后一帧算起。','',
        '| 段 | 实录余转 | SR9 余转 | 候选余转 | SR9 误差 | 候选误差 | 全回零误差，原版 → 候选 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,b in zip(old,new,strict=True):
        out.append(f"| {a['clip']} | {float(a['truth']):+.3f} | {float(a['prediction']):+.3f} | {float(b['prediction']):+.3f} | "
                   f"{float(a['bias']):+.3f} | {float(b['bias']):+.3f} | {float(a['total_reset']):+.3f} → {float(b['total_reset']):+.3f} |")
    out+=['',f'有符号余转误差合计 {totals[0][0]:+.3f}° → {totals[1][0]:+.3f}°，全回零误差合计 {totals[0][1]:+.3f}° → {totals[1][1]:+.3f}°。同向误差累加、反向误差抵消，选型按每段绝对值计。','',
          '## 连续闭环误差','',
          '| 指标 | SR9 | 候选 |','|---|---:|---:|']
    for k,label in [('end_deg','末帧相对航向偏差 °'),('yaw_deg','航向 RMSE °'),('yaw_peak','航向偏差绝对峰值 °'),
                    ('tilt_deg','倾角 RMSE °'),('peak','倾角最大误差 °'),('gyro','三轴角速度 RMSE rad/s'),
                    ('rate','偏航角速度 RMSE rad/s'),('leg','12 轴腿位 RMSE rad'),('wheel','4 轴轮速 RMSE rad/s')]:
        out.append(f'| {label} | {stats[0][k]:.5f} | {stats[1][k]:.5f} |')
    out+=['',f"全程 16 轴中 {sum(x1<x0)} 轴 RMSE 下降，{sum(x1>x0)} 轴上升。最大相对上升为 {axes[w]['axis']} 的 {gains[w]:.2f}%。"
         '完整表分别列出全程、前段和后段。','',
         '| 轴 | 单位 | SR9 RMSE | 候选 RMSE | 相对变化 |','|---|---|---:|---:|---:|']
    for i,a in enumerate(axes[:16]):
        out.append(f"| {a['axis']} | {a['unit']} | {x0[i]:.5f} | {x1[i]:.5f} | {gains[i]:+.2f}% |")
    out+=['','## 分开看控制器反馈与物理输出','',
          '连续闭环只在开始时读取前序状态，后续用同一份高层指令和模拟反馈生成 MIT。策略会随模拟反馈改变输出。'
          '物理对照则从每次高层回零前最近的 SR9 模拟状态分支，分别固定 SR9 已生成的 MIT 和同时段的实录 MIT。'
          '两两共享模拟状态、命令序列及 4 ms 或 0 ms 的逐轴应用时序。分支未写入实测反馈。原版 MIT 配原模型逐步复现连续基准。','',
          '| 保持期输入 | 前两段 MAE ° | 后两段 MAE ° | 前约 400 ms 全四段 MAE ° | 绝对误差改善段数 |','|---|---:|---:|---:|---:|']
    paired=[]
    for mode,title in [('policy','固定原版 MIT'),('recorded','固定实录 MIT')]:
        rr=[x for x in pair if x['mode']==mode]
        err=np.array([abs(vector(subset(rr,k),'bias')) for k in arms])
        short=np.array([abs(vector(subset(rr,k),'bias400')).mean() for k in arms])
        a,b=err.reshape(2,2,2).mean(2)
        wins=int(sum(err[1]<err[0]))
        if not (err[1]>err[0]).all() or any(r['bad_ms'] for r in rr):
            raise ValueError('fixed MIT diagnostics changed')
        paired.append(dict(mode=mode,improved=wins,mae=err.mean(1).tolist(),later=[float(a[1]),float(b[1])]))
        out.append(f'| {title} | {a[0]:.3f} → {b[0]:.3f} | {a[1]:.3f} → {b[1]:.3f} | {short[0]:.3f} → {short[1]:.3f} | {wins}/4 |')
    out+=['','仅降低保持输出时，固定 MIT 的 8 对余转绝对误差都增加。连续闭环前段的收益没有在同起点、同输入的分支中复现。'
           '实录 MIT 来自真机当时的状态，加载到模拟状态可能放大误差，不能据此认定单一电机故障或外推工况。'
           '400 ms 取不晚于边界的最后实测帧，实际约 395 至 400 ms。','',
           '## 数据和适用边界','',
           f"全程 IMU {src['imu']} 帧、关节 {src['joint']} 组、MIT {src['mit']} 组。三路最大板端间隔依次为 "
           f"{src['imu_max_ns']/1e6:.3f}、{src['joint_max_ns']/1e6:.3f}、{src['mit_max_ns']/1e6:.3f} ms。MIT 序号连续。"
           '仿真步长 0.5 ms，按实测时间取不晚于该帧的仿真值。航向来自 IMU 四元数的相对角，缺少外部位姿基准和独立制动时延测量。','',
           '四轮目标速度同时为零、Kp 为 0 且 Kd 为 5 时，倍率作用于整项限幅后的电机输出，包含前馈。'
           '这是执行器效率的敏感性假设，未修改原始 MIT、被动阻尼、模型权重或设备设置。下一次校验宜将回零前轮速、机身角速度和姿态匹配，另采独立双向重复及外部航向。','',
           '[预设](../plan.md) · [筛选](标定.csv) · [冻结](冻结.json) · [连续](连续.csv) · [回零](回零.csv) · [逐轴](逐轴.csv) · [百毫秒](百毫秒.csv) · [同指令](同指令.csv) · [来源](来源.json) · [判定](判定.json)']
    with (dest/'报告.md').open('x') as f:f.write('\n'.join(out)+'\n')
    with (dest/'判定.json').open('x') as f:
        json.dump(dict(device='P30W-C0-HW0D3',device_control=False,independent=False,accept=ok,
                  choice=chosen,base=BASE,mae=ma.tolist(),pairs=paired,axes_improved=int(sum(x1<x0)),
                  max_axis_pct=float(gains[w]),totals=totals),f,indent=2,allow_nan=False)
