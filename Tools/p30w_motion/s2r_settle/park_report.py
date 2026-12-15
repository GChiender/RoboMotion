"""Generate an immutable reviewed report after scoring the complete trial matrix."""
import json,sys
from pathlib import Path
import numpy as np
from .park_score import collect, compare, table, path, N, sha, need, offline


def name(r):
    return '/'.join(r[k] for k in ('id','model','mode','brake'))


def number(rows,k):
    return sum(r[k] for r in rows)


def affected(rows,k):
    return sum(bool(r[k]) for r in rows)


def high(rows,k):
    return max(r[k] for r in rows)


def build(rows,e,pairs):
    cases={name(r):r for r in rows}
    sub=[r for r in rows if r['extension_lost']]
    first={}
    for r in rows:first.setdefault(r['state_sha'],name(r))
    need(high(rows,'zero_ms')==min(r['zero_ms'] for r in rows)==180 and
         high(rows,'residual_commands')==min(r['residual_commands'] for r in rows)==9,'variable brake')
    need(not any(number(rows,k) for k in ('permits','invalid_review','enabled','nonzero_requests','reexcited')),'unexpected motion')
    need(not number(rows,'zero_load'),'wheel without support')
    slip=max(rows,key=lambda r:r['peak_slip_mm_s'])
    heading=max(rows,key=lambda r:r['heading_deg'])
    shift=max(rows,key=lambda r:r['shift_mm'])
    n=number(rows,'scheduler_ticks')
    a=max(abs(r['tail_yaw_deg']) for r in rows)
    report=f"""# P30W 失联后继续运行 30 秒

在 60 张平地图上逐例运行 480 次。故障确认后共 {n:,} 次本地调度，全部处于 REVIEW，保留 STOP、ALERT 和原任务索引。旧档结束时 480 次都已满足连续停稳，继续计算后有 **{len(sub)} 次再次超线**。这段时间的异常不能靠查看最后一帧发现。

## 数据和控制边界

- 原档来自工作树 unit_tests/task_p30w_s2r_clock/brake/loss，地图来自 unit_tests/task_p30w_s2r_initial/sites_verify/full。心跳停止和丢失一个后向图像各 240 条，分别在基准时刻后 220 ms 和 80 ms 检出。原试验已关闭横穿标记与暗场干扰。场次以同样的空场设置继续。
- 按两套动力学、两版制动分别重算，无跳过或替代。共 {len(first)} 条按全部机身状态逐字节去重后的轨迹。地图和动力学输入有复用，480 次不能当成独立随机样本。
- 原机策略和 MuJoCo 步长 0.5 ms，3.2 s 预热。复算到旧档终点，逐拍比对预热、姿态和关节、速度请求与执行命令、MIT、力矩统计、观测、双摄传递记录和调度回执。在同一个物理实例继续 1,500 拍，循环内保留控制器历史、求解状态、图检查点和故障锁存。
- 任务只运行原导航首段。原应用到达 REVIEW 后按停稳条件退出，本试验移除此退出点。保留本机 LangGraph Dispatch、双摄和心跳的虚拟时钟、观测、调速与物理更新。每 200 ms 真正调用本地调度器，延长窗口含 72,000 次，包含各原档末时刻重新验证的 480 个原决策，其后 71,520 个新决策，不包含延长终点。没有人工处理、任务成功回执、解除挂起或继续导航输入。对象是模拟心跳，未连接 GPT 服务、相机、主板或网络。
- 检出后的速度许可、非零新请求、归零后非零速度命令均为 0。原有斜坡仍留下 9 个非零命令拍，检出后 180 ms 归零。轮端制动和腿部支撑仍有力矩。此处不验证急停、下蹲、热安全或实机断联。

## 首次达标和重新越线

逐拍以平面速率 ≤10 mm/s 且机身 z 轴角速率绝对值 ≤0.05 rad/s 为合格，连续 25 拍的末拍记作停稳。中间一拍越线即撤销，需重新攒满 25 拍。原档结束于检出后 {min(r['duration_ms'] for r in rows)-30000}–{high(rows,'duration_ms')-30000} ms，模拟延长至各自结束后 30 s。共 {affected(rows,'lost')} 次首次停稳后丢失资格，其中原段 {affected(rows,'lost')-len(sub)} 次、延长段 {len(sub)} 次。最终 {number(rows,'final_still')}/480 达标。检出至首次停稳为 {min(r['first_stop_ms'] for r in rows)}–{high(rows,'first_stop_ms')} ms，最终稳定最迟 {high(rows,'final_stop_ms')} ms。

下表以旧档末端为 0 ms，负数表示原档内。越线拍只计物理读数超过阈值的帧，失效时间包含重新累积的停稳窗口。末列列出当前记录对应的首条相同状态序列。

|地图/模型/故障/制动|撤销 ms|重获 ms|超线拍数|峰速 mm/s|失效 ms|最早相同轨迹|
|---|---:|---:|---:|---:|---:|---|
"""
    for z in e:
        ref=first[cases[name(z)]['state_sha']]
        report+=f"|{name(z)}|{z['loss_ms']}|{z['recovered_ms']}|{z['exceed_samples']}|{z['peak_mm_s']:.4f}|{z['invalid_ms']}|{ref if ref!=name(z) else '本条'}|\n"
    report+=f"""
在延长段的 720,000 个控制采样上另用 cam.settle.stop 与同拍真值比较，观察误认 {number(rows,'observed_false_after')} 拍、漏认 {number(rows,'observed_miss_after')} 拍。故障锁存后独立停稳观测继续工作，许可仍由故障与调度共同阻断。真值用于审计，不给调度器作为放行输入。

延长段异常出现在 P29/P69 的 fit1 心跳故障、P46 的 SR9 心跳故障及 fit1 后向缺帧，各含两档制动。P29 和 P69 的机身状态字节相同，延长段共有 {len(set(x['state_sha'] for x in sub))} 条不同的再动轨迹。两种制动都不能消除这种再动。最大瞬时平面速率 {high(rows,'max_mm_s'):.4f} mm/s。没有新的速度请求，越线时也没有解除 REVIEW。

## 偏移和轮地接触

下表以各记录原档结尾的仿真机身位姿为零，报告延长段最大偏移。峰值均跨该组全部试次。fixed 为零速首拍 Kd 12，ramp 为首拍 8、次拍起 12。

|模型/故障/制动|次数|全段再动|延长段再动|水平偏移 mm|航向偏移 °|接触切向速率 mm/s|
|---|---:|---:|---:|---:|---:|---:|
"""
    for key in sorted({(r['model'],r['mode'],r['brake']) for r in rows}):
        items=[r for r in rows if (r['model'],r['mode'],r['brake'])==key]
        report+=f"|{'/'.join(key)}|{len(items)}|{affected(items,'lost')}|{affected(items,'extension_lost')}|{high(items,'shift_mm'):.3f}|{high(items,'heading_deg'):.3f}|{high(items,'peak_slip_mm_s'):.4f}|\n"
    report+=f"""
- 水平最大偏移 {shift['shift_mm']:.3f} mm，见 {name(shift)}。最大航向变化 {heading['heading_deg']:.3f}°，见 {name(heading)}。最大高度、横滚、俯仰变化分别为 {high(rows,'height_mm'):.3f} mm、{high(rows,'roll_deg'):.3f}°、{high(rows,'pitch_deg'):.3f}°。水平超过 80 mm 或航向超过 5° 共 {number(rows,'outside')} 条。这里借用到点误差做筛查，未把它当作实机长停限值。
- 有 {sum(r['heading_deg']>1 for r in rows)} 条航向变化超过 1°。末 10 秒两端仍可相差 {high(rows,'tail_walk_mm'):.3f} mm 或 {a:.3f}°，两数分别取极值。持续满足短窗速度阈值仍可能积累位姿误差。若未来要恢复，仍需独立定位复测和人工复核。
- 最小轮地支持力 {min(r['min_normal_n'] for r in rows):.3f} N。峰值切向滑速 {slip['peak_slip_mm_s']:.4f} mm/s，见 {name(slip)} 的 {slip['peak_slip_wheel']} 轮，发生在 +{slip['peak_slip_at_ms']:.1f} ms。每轮每个控制周期只抽最后一个 0.5 ms 物理步的接触，取轮几何中心线速度加角速度叉乘接触点相对轮心的位置，取水平模长，多点取最大。单轮采样速率矩形积分最大 {high(rows,'slip_sum_mm'):.3f} mm。机身偏移还可来自姿态与轮滚动，不能归因于纯滑移。采样未覆盖每个物理步，不能断言瞬时从不打滑或离地。
- 检出至长停结束，限幅前超过 60 N·m 共 {number(rows,'over')} 个物理步，单看延长段 {number(rows,'over_after')} 个，延长段峰值需求 {high(rows,'peak_after_nm'):.4f} N·m。成对比较中有 {sum(p['delta_old_end_ms']!=0 for p in pairs)} 对原档结束时刻不同，位姿基准随原档变化，不能把逐对差直接解释为控制器收益。

## 复算与字段

在工作树根运行。只审计已封存结果时跳过生成轨迹一步，并将 out 指向已保存的失联长停01。重跑仿真应选同一实验目录内未占用的新目录。复核依赖原地图及输入档案，设计.json 和逐次.csv 保留散列。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
out="$HOME"/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/失联长停01
"$py" -m unittest discover -s unit_tests/task_p30w_s2r_settle/park
# 仅首次模拟执行，拒绝已存在目录
"$py" -m s2r_settle.park "$out"
"$py" -m s2r_settle.park_score "$out"
"$py" -m s2r_settle.park_report "$out"
(cd "$out" && sha256sum -c SHA256SUMS)
```

轨迹 NPZ 每条从故障检出算起。state 为真值 xyz、四元数 wxyz、线速度 xyz、角速度 xyz，包含末端。channels 及 columns 为周期开始时的观测、请求与实际斜坡命令的最大绝对分量和该周期的轮端峰值与超限步数。graph、events 是绝对毫秒和逐次调度结果。slip、normal、wheels 按 FL/FR/RL/RR 保存 m/s、N。再动.csv 的 loss_from_fault_ms 相对故障检出，loss_ms 和 recovered_ms 相对原档末端。配对.csv 为 ramp 减 fixed。原记录与派生文件不含真机新采样。
"""
    return report


def identical(file,data):
    if file.is_file():need(file.read_bytes()==data,'different '+file.name)
    else:
        with file.open('xb') as f:f.write(data)


def main():
    offline()
    base=Path(sys.argv[1])
    rows,e=collect(base)
    pairs=compare(rows)
    need(len(rows)==480 and len(pairs)==240 and len(list((base/'轨迹').glob('*.npz')))==480,'count')
    table(base/'逐次.csv',rows)
    table(base/'配对.csv',pairs)
    if e:table(base/'再动.csv',e)
    text=build(rows,e,pairs)
    identical(base/'失联长停.md',text.encode())
    here=Path(__file__)
    files=[here,here.with_name('park_score.py'),here.with_name('park.py')]
    identical(base/'复算代码.json',json.dumps({f.name:sha(f) for f in files},indent=2).encode())
    paths=sorted(p for p in base.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    need(sum(p.stat().st_size for p in paths)<249000000,'storage limit')
    identical(base/'SHA256SUMS',''.join(f'{sha(p)}  {p.relative_to(base)}\n' for p in paths).encode())
    print(len(rows),'records,',len(paths),'hashes',sha(base/'SHA256SUMS'))


if __name__=='__main__':main()
