"""Rebuild the annotated comparison from metric tables."""
import csv,sys
from pathlib import Path
import numpy as np
from .cycle import COUNTS,CHANNELS,LABELS

def read(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=COUNTS[name]:raise ValueError('incomplete '+name)
    return rows

def select(rows,series,kind,event='all',trial=0,**terms):
    return [r for r in rows if r['series'].startswith(series) and r['kind']==kind and
       (r['event']==event or event=='core' and r['event']!='all') and int(r['trial'])==trial and
       all(r[k]==v for k,v in terms.items())]

def mean(rows,name):
    return np.average([float(r[name]) for r in rows],weights=[int(r['frames']) for r in rows])

def report(root):
    axes,total,freq,time,alt=[read(root,n) for n in COUNTS]
    for r in axes:
        if abs(float(r['rmse'])**2-sum(float(r[k]) for k in LABELS))>1e-10:raise ValueError('balance')
    msg=['''# 轮速与腿位为何随航向改善而变差

**连续四转中，轮速误差增量几乎都集中在约 2 Hz 的相位差上。** 腿位还受到均值变化与起停段影响。按 C 低速记录得到的第 15 号参数仍不适合替换原模型。应优先核对换向动作的初始关节相位、每段主峰与前一段结束后的状态，再复核轮地接触。

P30W-C0-HW0D3，历史 C 四段保留原中止标记，D 连续四转 52.2 秒。27 种已封存物理参数共 135 条自由仿真均按原始板时重算。0 为 full，15 为 C 场选出的候选。没有新实机、外部位姿或独立留出验证。此分析没有对齐波形、重设中间状态或修正时延。

## 同一板端时刻的误差

C 的 3335 帧和 D 的 2610 帧分别汇总，每 20 ms 一帧，跳过起始点。关节与 IMU 使用不晚于该时刻的实测，允许最大年龄分别为 4 和 10 ms。各段按帧数加权均方误差后再开方，C 的数值与四次 RMSE 简单平均略有不同。下表中变化均为 15 减 0。腿位单位为 rad，轮速与陀螺为 rad/s。均方误差 MSE 及各分项的单位为对应量的平方。

|场次|组|原 RMSE|候选 RMSE|MSE 变化|均值项变化|主频带包络项变化|主频带相位项变化|其余变化|
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
    names={'leg':'腿位','wheel':'轮速','gyro':'陀螺'}
    def pair(data,c,k,event='all',**terms):
        selected=[select(data,c,k,event,t,**terms) for t in (0,15)]
        return lambda key:np.array([mean(r,key) for r in selected])
    def diff(values):
        return lambda key:float(np.diff(values(key))[0])
    for c in 'CD':
        band='low' if c=='C' else 'stride'
        for k,n in names.items():
            values=pair(total,c,k)
            delta=diff(values)
            a,b=np.sqrt(values('mse'))
            parts=[delta('mse'),delta('bias_sq'),delta(band+'_amp'),delta(band+'_phase')]
            parts.append(parts[0]-sum(parts[1:]))
            msg.append(f'|{c}|{n}|{a:.5f}|{b:.5f}|'+''.join(f'{v:+.5g}|' for v in parts))
    msg.append('''
主频带按初看实录后的探索性定义，C 为 0.3 至 1.5 Hz，D 为 1.5 至 2.75 Hz，均含下界、不含上界。各带解析信号的模长描述局部振幅。每带的 MSE 恰好等于模长差平方均值的一半与相位项之和。相位项按两侧模长乘积加权，角差为零则该项为零。各带再加上均值差平方和奈奎斯特频点项，逐轴还原原板时 MSE。观察有限区间会有频带泄漏。频率和相位只用于诊断，不能解释为电机时延。

## D 场核心区与其他时段

每次以转向指令有效区间去掉头尾各 1.5 秒，四个核心区共 1421 帧，其他时段 1189 帧。按区间分析与按频带分析各自分解同一项，两者不能相加。各项有正有负，单项增量除以总净增量可超过 100%。
''')
    for k in ['leg','wheel']:
        all_d=diff(pair(total,'D',k))
        core_d=diff(pair(total,'D',k,'core'))
        stage=diff(pair(time,'D',k))
        bounds=[diff(pair(alt,'D',k,label=l))('phase')/all_d('mse') for l in ['narrow','wide']]
        msg.append(f"- {names[k]}新增 MSE 中，主频带相位项占 {all_d('stride_phase')/all_d('mse'):.1%}。改用 1.75 至 2.5 Hz 或 1.25 至 3 Hz 得到 {bounds[0]:.1%} 和 {bounds[1]:.1%}。按时间分，核心区贡献 {stage('core_part')/all_d('mse'):.1%}。只在核心区分解，相位项占该区新增 MSE 的 {core_d('stride_phase')/core_d('mse'):.1%}。")
    msg.append('''
D 陀螺的核心段与外侧变化方向相反。实测三轴合并主峰约 6.25 至 6.47 Hz，0 与 15 的仿真主峰约 2.12 至 4.31 Hz。全部 108 个 D 陀螺窗口都不满足同频带条件，跳过同频相位解释。C 低速腿位的均值项增大，而核心区误差反而下降，不能套用 D 的归因。

## 频差与相角

Hann 加权的去均值信号在 0.3 至 12 Hz 内按组内功率和取最大峰。以下为 12 腿轴实测与仿真主峰，单位 Hz。末两列为初段共同相位差，按周期数表示，正号为仿真领先。D 用实测主峰在 2 秒滑窗内复解调，首个滑窗从进入核心区开始。谱峰按补零采样，三位小数便于复算，不能当成测量精度。

|动作|实测|原仿真|候选仿真|原滑窗相位斜率 Hz|候选斜率 Hz|原初段|候选初段|
|---|---:|---:|---:|---:|---:|---:|---:|''')
    for e in ('D1L','D1R','D2L','D2R'):
        v=pair(freq,'D','leg',e)
        msg.append(f"|{e}|{v('real_hz')[0]:.3f}|"+''.join(f'{x:+.3f}|' for x in [*v('sim_hz'),*v('drift_hz'),*v('first_cycles')]))
    msg.append('''
两次左转仿真偏快，两次右转偏慢。D1R 的候选主峰更接近实测，但进入核心区时已多落后约 0.066 个周期。D2R 的滑窗斜率基本未变，初相却从领先变成落后。这两段都不支持仅按统一步频或单一时延解释。

进一步分解每个核心区的主频带相位项。令每一时刻的仿真解析信号乘以实测解析信号的共轭，再按组内各轴平均得到复数序列。依次比较各轴模长平均、组内向量模长平均、对固定主峰差的复指数投影模长、整窗平均向量模长与其实部。相邻之差依次对应轴间不一致、其余时间分散、频差投影与整窗共同角差。投影项允许为负。整窗共同角差包含初始偏差和后续累积，不能等同于纯初始误差。
''')
    for k in ['leg','wheel']:
        d=diff(pair(freq,'D',k,'core'))
        msg.append(f"- {names[k]}核心区新增的主频带相位项中，整窗共同角差占 {d('offset')/d('phase'):.1%}，频差投影占 {d('frequency')/d('phase'):.1%}，其余时间分散与轴间不一致共占 {(d('dispersed')+d('across_axes'))/d('phase'):.1%}。")
    msg.append('''
## 连续 D 场逐轴原时刻对照

|轴|原 RMSE|候选 RMSE|MSE 变化|主频带相位项变化|
|---|---:|---:|---:|---:|''')
    for k in CHANNELS:
        for r in select(axes,'D',k):
            a,b=pair(axes,'D',k,axis=r['axis'])('rmse')
            d=diff(pair(axes,'D',k,axis=r['axis']))
            msg.append(f"|{r['axis']}|{a:.5f}|{b:.5f}|{b*b-a*a:+.5g}|{d('stride_phase'):+.5g}|")
    msg.append('''
右后髋和右后轮退化最大，左前轮却略有改善。对同一场次 27 种参数的比较只能说明这些设置的敏感性，不能判定真实硬件故障。C 核心段周期较少。主峰落在不同频带、与选定频带不符或比值大于 1.5 时，频率表中 identified 为 0，不解释峰差投影。

[逐轴](分解.csv) · [同组分解](汇总.csv) · [主峰和相角](频率.csv) · [阶段](阶段.csv) · [改变频带](敏感性.csv) · [输入摘要](回执.json)
''')
    return '\n'.join(msg)

if __name__=='__main__':
    root=Path(sys.argv[1])
    with (root/'报告.md').open('x') as f:f.write(report(root))
