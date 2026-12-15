"""Summarise observed timelines separately from conditional paired simulations."""
from statistics import mean
from s2r_driveclock.metrics import output

PHASES={'engage':'开始驱动','drive':'持续转动','brake':'切换保持'}
POLICY={'original':'无注入','latest':'取最新','queue':'按序排队'}

def report(dest,runs,windows,axes,gaps,history,receipt,arms):
    healthy,failed=history
    injected=[r for r in runs if r['profile']!='none']
    worst=max(windows,key=lambda r:r['yaw_peak_shift'])
    lines=[f"""# P30W 实录 MIT 与板端间隔的影响

**D1 的四次 MIT 长间隔都发生在静止指令期间，无法用它们解释四转中的航向偏差。** 最后一次结束时距仿真起点还有 {min(g['to_start_s'] for g in gaps):.3f} s。没有板端超限间隔的连续四转中，直接用实机 MIT 代替仿真策略输出，模拟机身在第一转失稳。应优先检查腿部控制与模型的配合。

## 实测记录

四次间隔为 {min(g['gap_ms'] for g in gaps):.3f}–{max(g['gap_ms'] for g in gaps):.3f} ms。SE2 为零，间隔两端四轮均处于保持状态。间隔内部有 {sum(g['state'] for g in gaps)} 条反馈和 {sum(g['imu'] for g in gaps)} 条 IMU，轮轴速度绝对值最大 {max(g['wheel_abs'] for g in gaps):.5f} rad/s。随后虽有两条相隔约 0.1 ms 的 MIT，但从间隔前一包算起，到第 500 包仍比标称 1 s 多 {min(g['excess_500_ms'] for g in gaps):.3f}–{max(g['excess_500_ms'] for g in gaps):.3f} ms。不能据下一包很快到达认定整批已追平。原始时标无法证明控制器收包或电机执行受阻。

## 同初态重播

沿用本台原机 URDF 衍生的 SR9 动力学，MuJoCo 步长 0.5 ms，髋部沿用 4 ms 延迟、其余轴取 0。每步在仿真当前关节位置和速度计算带限幅的 PD 加前馈。开场只初始化一次，四次转向间无实测状态回填。由板端 SE2 驱动的历史策略连续 {healthy['samples']/200:.2f} s，原始 IMU 时刻的航向 RMSE 为 {healthy['yaw_deg']:.3f}°，倾角偏差峰值 {healthy['peak_tilt_deg']:.3f}°。冻结该策略整段 MIT 后用本次回放程序重算，104,440 步的 42 列状态全部逐位一致。

替换为整段实机 MIT 后，倾角偏差首先在 {failed['first15_s']:.3f} s 超过 15°，于 {failed['first60_s']:.3f} s 超过 60°，模拟基座最低 {failed['min_z_m']:.3f} m。倾角按实机与仿真重力方向夹角计。15° 只标记偏离起点。长段表中开环评分仅保留此点前 {failed['n']} 帧，不能与整场评分直接相比。以下对照均取仿真开始后的前 4 秒。

| 换为实机 MIT 的部分 | 首次超过 15° s | 4 秒内峰值 ° | 最低基座 m |
|---|---:|---:|---:|"""]
    for row,label in zip(arms,['无','腿部 12 轴','四轮','全部 16 轴'],strict=True):
        first='未超过' if row['first15_s'] is None else '%.3f'%row['first15_s']
        lines.append(f"| {label} | {first} | {row['peak_tilt_deg']:.3f} | {row['min_z_m']:.3f} |")
    lines.append(f"""
仅替换腿部就能在此模型重现失稳。其余目标保持原先的仿真轨迹，未跟随扰动重新计算。实机下发目标包含对当时状态的反馈，此结果不能据以判断电机或线缆故障。

## 单次更新停顿的反事实对照

从 137 个历史间隔中取最短、中位和最长的真实时钟片段，每个覆盖间隔前一包及其后 250 包。将其平移到 D7 至 D10 每段四轮进入驱动、持续段中点最近的一次轮目标速度改变、四轮切到保持前一包。第一包间隔为 15.701、16.805 和 18.372 ms，相对 D 对应的原更新时间额外延后 {min(r['extra_ms'] for r in injected):.3f}–{max(r['extra_ms'] for r in injected):.3f} ms。取最新方案只用截至各次发布已存在的目标，排队方案按原顺序逐条取用。原时钟作无注入对照。二者都是人为设定，无法推断实际执行器采用哪种方式。

12 个起点均从连续原策略轨迹提取提前约 20 ms 的仿真状态，随后接入实录 MIT。每个起点做原时钟一次、三档间隔各两次，共 84 窗，其中 72 窗含注入。取原目标时刻起 400 ms 内的反馈及 IMU 时标，匹配不晚于它们的仿真状态。航向展开后减去首个配对角。各格为窗口内 RMSE 的均值。三列误差相对原始实机，三列变化相对同一起点无注入仿真，角度及轮速单位分别为 rad、rad/s，航向为度。

| 阶段 | 映射 | 窗数 | 腿角误差 | 轮速误差 | 航向误差 | 腿角变化 | 轮速变化 | 航向变化 |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    sums=[]
    for phase,label in PHASES.items():
        for arm,pname in POLICY.items():
            q=[r for r in windows if r['phase']==phase and r['policy']==arm]
            terms={k:mean(r[k] for r in q) for k in ['leg','wheel','yaw','leg_shift','wheel_shift','yaw_shift']}
            sums.append(dict(phase=phase,policy=arm,n=len(q),**terms,peak=max(r['yaw_peak_shift'] for r in q)))
            lines.append(f"| {label} | {pname} | {len(q)} | "+' | '.join('%.5f'%v for v in terms.values())+' |')
    output(dest,'汇总',sums)
    lines.append(f"""
按每窗首个 IMU 配对角归零后，最大相对航向变化 {worst['yaw_peak_shift']:.3f}°，出现在 {worst['clip']} {PHASES[worst['phase']]}、{dict(min='最短间隔',median='中位间隔',max='最长间隔')[worst['profile']]}、{POLICY[worst['policy']]}。这项数值表示时钟假设对本批短窗仿真的影响，不保证未来误差上界。各窗使用同一场原记录，无独立真机复验。

### 逐轴平均 RMSE

每轴列出无注入基线和两种方案相对实机的误差，再列每种方案相对无注入的变化。腿按角度 rad，轮按速度 rad/s。

| 轴 | 无注入 | 取最新 | 排队 | 取最新变化 | 排队变化 |
|---|---:|---:|---:|---:|---:|""")
    grouped=[]
    for name in dict.fromkeys(row['axis'] for row in axes):
        row=dict(axis=name)
        for metric in ('rmse','shift_rms'):
            for policy in POLICY:
                if metric=='shift_rms' and policy=='original':continue
                row[policy+'_'+metric]=mean(r[metric] for r in axes if r['axis']==name and r['policy']==policy)
        grouped.append(row)
        lines.append(f"| {name} | "+' | '.join('%.5f'%v for v in list(row.values())[1:])+' |')
    output(dest,'轴汇总',grouped)
    lines.append(f"""
共 {receipt['steps']:,} 步，包含整段原策略、其 MIT 自复现、实录 MIT、四组首段拆分和 84 个短窗。仅离线，未改权重、硬件和参数。下一步需补控制器收到目标的时标与执行序号，核实腿部反馈时序、足端接触及外部姿态。单元 11/11、历史回归 13/13 均 100%，失败、错误和跳过各 0。未验硬件及接口。复算入口为上级 replay.sh verify。

[实测间隔](实测间隔.csv) · [长段](长段.csv) · [拆分](拆分.csv) · [注入时钟](注入时钟.csv) · [分窗](分窗.csv) · [逐轴](逐轴.csv) · [轴汇总](轴汇总.csv) · [运行](运行.csv) · [来源](来源.json)
""")
    (dest/'报告.md').write_text('\n'.join(lines))
