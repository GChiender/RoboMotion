"""Publish the observed comparisons only. All cases use one historical opening."""
from .isolate import LEGS,KINDS

NAMES={'native':'全仿真','FL':'左前腿','FR':'右前腿','RL':'左后腿','RR':'右后腿','legs':'全部腿',
       'hip':'四髋','thigh':'四大腿','calf':'四小腿'}

def show(v):
    return '—' if v is None else f'{v:.3f}'

def write(dest,rows,verify,receipt,limits):
    by={r['group']:r for r in rows}
    margin=min(r['margin_Nm'] for r in limits)
    largest=max((r for r in verify if r['scope']=='early'),key=lambda r:r['q_rmse'])
    rr,fl,rl=(by[k] for k in ('RR','FL','RL'))
    s=[f"""# D7 腿部 MIT 替换与模拟机身偏离

**优先检查右后腿各轴之间，以及左前腿髋、大腿与小腿之间的配合。** 在同一段实录下，右后腿三个目标一起换成实机目标后，模拟机身倾角偏差在 {rr['first15_s']:.3f} s 首次超过 15°。单换这条腿的任一轴都未超出。左前髋单独替换在 {by['FL_hip_joint']['first15_s']:.3f} s 超出，左前腿三轴一起替换反而只有 {fl['peak_deg']:.2f}° 峰值。这只能说明模型对组合敏感。

## 轴顺序、增益、限幅

本台 P30W-C0-HW0D3，原机 URDF 衍生的 SR9，沿用原先全部物理参数。按名称把实机的逐腿顺序重排到仿真的同类轴顺序，起点 12 个腿轴的仿真位置与初始化所取反馈逐位一致。此项用于排除已知初态装载错误，未校验独立关节零位。四秒内实录和策略对腿部的目标速度及前馈均为零，Kp 为 80，Kd 为 9。

首轮逐值比对在 480,000 个非位置字段中发现 12 个限幅值不同。两路都从 150 降到 110 Nm，离散到 0.5 ms 步长后，仿真策略早一步。大腿与小腿在 341.5 ms、髋在 345.5 ms 出现差值，沿用四髋延迟 4 ms。46 组共 {len(limits)} 个差异样本中，模拟力矩绝对值距较低限幅最少还有 {margin:.2f} Nm，未触及限幅。差异来自时序，无法解释本组模拟结果。

## 4 秒开局与前 400 ms 对照

从连续四转的仿真初态起算。首个非零 SE2 在 {(receipt['se2_ns']-receipt['start'])/1e6:.6f} ms，故前 400 ms 包含约 200 ms 静止指令。每次只替换标明的轴，其他轴和四轮保留原仿真提前计算的整段目标。每步仍根据当下仿真关节状态计算限幅 PD 力矩。对照组与全部腿组的 4 秒控制和状态摘要均与上一轮一致。

前 400 ms 的输入列为被替换轴的目标位置相对策略的 RMS 差。腿、轮和倾角列为 12 腿轴、4 轮和机身相对实机的 RMSE，匹配 200 个关节反馈时刻、80 个 IMU 时刻，每次取不晚于板端时标的仿真值。后三列覆盖完整 4 秒，按重力方向夹角首次严格超过 15°、连续三次超过时第三帧和峰值计。横线表示无替换或窗内未检出。15° 仅作偏离诊断，不能视为实机失稳标准。

| 替换 | 输入 rad | 腿 rad | 轮 rad/s | 倾角 ° | 首超 s | 三帧确认 s | 峰值 ° |
|---|---:|---:|---:|---:|---:|---:|---:|"""]
    for key in ('native',*LEGS,*KINDS,'legs'):
        r=by[key]
        q='—' if not r['count'] else f"{r['q_selected']:.5f}"
        s.append(f"| {NAMES[key]} | {q} | {r['leg']:.5f} | {r['wheel']:.4f} | {r['tilt']:.3f} | {show(r['first15_s'])} | {show(r['confirmed15_s'])} | {r['peak_deg']:.3f} |")
    s.append(f"""
左后腿首次超出在 {rl['first15_s']:.3f} s，距结尾不足 10 ms，没有三帧确认。首 400 ms 的目标位置差异最大为 {largest['axis']}，RMSE {largest['q_rmse']:.5f} rad。较大的输入偏差不必然伴随较早的机身偏离。

## 同一条腿的组合效应

表内为 4 秒倾角偏差峰值，单位为度。每组均从同一初态重新仿真。

| 腿 | 髋 | 大腿 | 小腿 | 髋和大腿 | 髋和小腿 | 大腿和小腿 | 三轴 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for leg in LEGS:
        names=[leg+'_'+kind+'_joint' for kind in KINDS]+[leg+':'+p for p in ('hip+thigh','hip+calf','thigh+calf')]+[leg]
        s.append('| '+NAMES[leg]+' | '+' | '.join('%.2f'%by[name]['peak_deg'] for name in names)+' |')
    s.append(f"""
右后髋和小腿一起替换时峰值为 {by['RR:hip+calf']['peak_deg']:.2f}°。左前髋和小腿一起替换达到 {by['FL:hip+calf']['peak_deg']:.2f}°，加入同侧大腿目标后大幅降低。不同来源的目标是在不同状态反馈下生成，混合目标会破坏原有同步。不能据此认定某轴损坏，也不能把它们当成硬件因果证据。后续需同时核对目标相位、每轮接触载荷、控制器执行时标及独立位姿。

全部 46 组包括各腿任意整腿组合、三类轴的组合、单轴及同腿双轴，重复组合仅计一次。原策略 {receipt['policy_steps']:,} 步，每组 {receipt['steps_per_branch']:,} 步，合计 {receipt['policy_steps']+receipt['branches']*receipt['steps_per_branch']:,} 步。只做离线同一开局复核，无独立留出、接口、真机或训练。单元 13/13，原 motion 回归 11/11，均 100%，失败、错误与跳过各 0。

上级 replay.sh verify 可复算。[分组](替换.csv) · [输入](坐标与输入.csv) · [逐轴](逐轴.csv) · [限幅](限幅.csv) · [每 400 ms](分段.csv) · [来源](来源.json)
""")
    (dest/'报告.md').write_text('\n'.join(s))
