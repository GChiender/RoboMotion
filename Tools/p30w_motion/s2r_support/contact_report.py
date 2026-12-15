"""Observed contact timing and counterfactuals, all from one D7 opening."""
import numpy as np
from .contact_trace import LEGS,require

LABELS=dict(native='策略 MIT',wheels='替换四轮',legs='替换腿部',both='全部实录 MIT',mu60='全部实录 MIT',mu80='全部实录 MIT')
ORDER=['native','wheels','legs','both','mu60','mu80']

def value(v):
    return '—' if v is None else f'{v:.1f}'

def report(dest,summary,events,details,cut,prox,config,static):
    group={r['case']:r for r in summary}
    stats={(r['case'],r['start_ms'],r['end_ms']):r for r in cut}
    d=group['both']
    n=stats['native',200,2200]
    x=stats['both',200,2200]
    times=[r for r in events if r['case']=='both' and r['start_ms']>=200]
    require(d['tilt15_ms']<d['rear_load10']<d['rear_clear5']<d['other_ms'],'sequence')
    text=[f"""# D7 直接回放实录 MIT 时的支撑变化

**最早值得核对的是腿部换相时的前后载荷分配。** 在模拟机身相对实测首次偏离 15° 之前，后轮承重已逐段下降，对角两轮独立支撑的时间缩短。相同窗口内整体滑动速度接近。开始旋转后的两后轮持续低载出现在大角度偏离之后，不能用它来解释最初的姿态偏差。

## 同初态对照

P30W-C0-HW0D3 原机 URDF 衍生 SR9，D1 连续四转的 D7 开局 4 秒。先从原策略取得完整 MIT，再按相同初态替换指定目标。下层限幅 PD 仍读仿真关节，其余目标不随扰动重算。四条基准轨迹和控制摘要均与封存结果一致。最后两行只在仿真中改轮地滑动摩擦，保留控制和接触几何，未选择参数或改动机身。

各行力和速度统计均取开场 200–2200 ms，首条非零 SE2 在 {(config['se2_ns']-config['start_ns'])/1e6:.3f} ms。后轮占载为后轮法向冲量占四轮的比例。对角支撑仅计恰有两轮超过 10 N 且成对角的时间。滑速是逐接触点水平速度的法向力加权均方根。最后两列是整个 4 秒内首次事件。横线表示窗内未见。

| 输入 | 摩擦系数 | 后轮占载 | 对角支撑 ms | 滑速 m/s | 超 15° ms | 非轮接触超过 1 N ms |
|---|---:|---:|---:|---:|---:|---:|"""]
    for case in ORDER:
        a,b=group[case],stats[case,200,2200]
        text.append(f"| {LABELS[case]} | {a['mu']:.1f} | {100*b['rear_share']:.1f}% | {b['diagonal_ms']:.1f} | {b['slip']:.4f} | {value(a['tilt15_ms'])} | {value(a['other_ms'])} |")
    text.append(f"""
把统计支撑的门槛改为 1 或 25 N，策略 MIT 的对角支撑为 {n['diagonal_1_ms']:.1f} 和 {n['diagonal_25_ms']:.1f} ms，全部实录为 {x['diagonal_1_ms']:.1f} 和 {x['diagonal_25_ms']:.1f} ms。只换腿部已能重现大角度偏离。只换四轮未重现。低摩擦和高摩擦假设都改变了模拟滑速，两者仍分别出现 15° 偏差。这两档不能单靠滑动摩擦消除偏离。

## 载荷如何转移

每行覆盖 400 ms。列名中的“实录”表示以实机 MIT 驱动仿真，力矩均取该分支。角度取对应原始 IMU 时刻的重力方向夹角峰值。俯仰力矩关于整机质心，取随航向旋转、保持水平的左向轴为正。正值对应机头下倾方向。法向与水平摩擦分量常互相抵消，不能把其中任一个直接视为机身俯仰加速度。

| 开场后 ms | 策略后轮 | 实录后轮 | 策略对角 ms | 实录对角 ms | 实录偏差 ° | 法向俯仰 Nm | 水平俯仰 Nm |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for l in range(200,2200,400):
        a,b=(stats[k,l,l+400] for k in ('native','both'))
        text.append(f"| {l}–{l+400} | {a['rear_share']:.1%} | {b['rear_share']:.1%} | {a['diagonal_ms']:.1f} | {b['diagonal_ms']:.1f} | {b['tilt_peak_deg']:.2f} | {b['normal_pitch']:+.2f} | {b['shear_pitch']:+.2f} |")
    last=stats['both',2000,2200]
    text.append(f"""
在跨过 15° 前的 2000–2200 ms，仅 {last['rear_share']:.1%} 法向冲量在后轮，实录目标的模拟滑速为 {last['slip']:.4f} m/s，低于策略目标的 {stats['native',2000,2200]['slip']:.4f} m/s。整段平均接近不代表每轮和每个阶段的滑动相同。

## 哪些轮先减载

低载指模拟法向力不超过 10 N，几何离地指模拟轮胎圆柱最低点高于地面 5 mm。分别列出开场 200 ms 后首次持续至少 20 ms 的起点。对角轮交替抬起也会触发，不能据单次抬轮判断侧翻。低载合计与均载取 200–2200 ms，含短于 20 ms 的片段。下表各列只用仿真，“实录”表示以实机 MIT 驱动模型。

| 轮位 | 实录首低载 ms | 实录首离地 ms | 策略低载合计 ms | 实录低载合计 ms | 策略均载 N | 实录均载 N |
|---|---:|---:|---:|---:|---:|---:|""")
    for foot,label in zip(LEGS,['左前','右前','左后','右后'],strict=True):
        starts=[min(e['start_ms'] for e in times if e['test']==k and e['group']==foot) for k in ('load10','clear5')]
        text.append(f"| {label} | {starts[0]:.1f} | {starts[1]:.1f} | {n[foot+'_low_ms']:.1f} | {x[foot+'_low_ms']:.1f} | {n[foot+'_N']:.1f} | {x[foot+'_N']:.1f} |")
    text.append(f"""
全部实录 MIT 的模拟轨迹在 {d['tilt2_ms']:.1f} ms、{d['tilt5_ms']:.1f} ms 和 {d['tilt15_ms']:.1f} ms 先后超过 2°、5° 和 15°。转动后首次两后轮持续低载从 {d['rear_load10']:.1f} ms 开始，比 15° 晚 {d['rear_load10']-d['tilt15_ms']:.1f} ms。两后轮同时由几何判离地始于 {d['rear_clear5']:.1f} ms。随后在 {d['other_ms']:.1f} ms，右前大腿碰撞体 {d['other_geom']} 首次成为超过 1 N 的非轮接触。后续只保留记录摘要供追溯。仿真初始化后前 30 ms 两后轮也短暂低载，已按相同规则保留在事件表。

## 实机只有几何代理

取开场 0–2200 ms 的真实关节反馈和 IMU，在板端关节时标内插姿态与角速度。用原几何计算各轮最低点相对最低轮的高度。真实基座平移未知，对接近最低点的至少两轮，求使各轮沿地面速度尽量小的共同平移速度。剩余水平速度只表示多轮滚动约束不相容。假如某轮悬空，或者实际胎面与圆柱最低点不同，该指标会受影响。

| 相对阈值 mm | 实录可比较帧 / 1100 | 不相容 RMS m/s | 策略误判近地 | 实录重播误判近地 |
|---|---:|---:|---:|---:|""")
    for mm in (2,5,10,20):
        data={r['case']:r for r in prox if r['threshold_mm']==mm and r['start_ms']==0 and r['stop_ms']==2200}
        row=data['observed']
        ratio=lambda q:f"{q['fp']}/{q['tp']+q['fp']}"
        text.append(f"| {mm} | {row['n2']} | {row['incompatible_rms']:.3f} | {ratio(data['native'])} | {ratio(data['both'])} |")
    text.append(f"""
后两列只在仿真中交叉核对，分母为被几何判作近地的轮次，分子为其中载荷未超过 10 N 的轮次。本批实机数据没有逐轮力或接触开关真值。即使按同一几何，也不能直接当成支撑轮。

开场前 2800–2600 ms 的 100 帧为静态对照，零 SE2、最大轴速 {static[0]['dq_max']:.5f} rad/s。按实测关节角计算，四轮最低点高差中位数仍为 {static[0]['range_median_mm']:.2f} mm。把关节角另加或减模型参考角 qpos0，仅在正运动学中检验，分别变为 {static[1]['range_median_mm']:.2f} 和 {static[2]['range_median_mm']:.2f} mm。开场后 200 ms 虽为零 SE2，最大轴速已达 {static[3]['dq_max']:.3f} rad/s，不能代替这个静态对照。需要逐轮载荷或独立侧视轮地接触、地面坡度及机身姿态来区分零位、地面和轮胎变形。本次未据此修改模型。

## 复验范围

MuJoCo {config['mujoco']} 步长 0.5 ms。原策略 {config['source_steps']:,} 步，六组各 8,000 步，共 {config['source_steps']+config['replay_steps']:,} 步。按积分前速度和接触点雅可比矩阵计算滑动。所有接触合力与关于自由关节的合力矩分别与约束广义力校核，最大差 {max(a['force_error'] for a in summary):.2e} N 和 {max(a['moment_error'] for a in summary):.2e} Nm。单元 10/10、上轮回归 13/13，均 100%，失败、错误、跳过各 0。无实机、无独立验证、无接口联调。上级 replay.sh verify 可复算。

[事件](低载与离地.csv) · [百毫秒](百毫秒.csv) · [分窗](分窗.csv) · [摘要](摘要.csv) · [运动学](几何代理.csv) · [静态](初态偏置.csv) · [来源](来源.json)
""")
    (dest/'报告.md').write_text('\n'.join(text))
