"""Rebuild the offline paired-sensor/station overlay. No interfaces to the robot."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from s2r_rebound.pair_history import measure
from s2r_impact.archive_local import b
from .frame_panel import matrix
from .frame_delay import M,HOME,delay_rows,sha,dump,require

def check_source(rows):
    # Reread IMU quaternions. Camera rotation increments and host arrivals
    # come from the frozen, individually hashed historical frame tables.
    packets=list(measure())
    d=[p for p in packets if p['event'].startswith('D') and p['n']==10]
    require(len(packets)==884 and len(rows)==len(d),'rebuild')
    for x,r in zip(d,rows):
        for key in ('event','rear_seq','front_seq','strict','separate'):
            require(x[key]==r[key],'identity')
        for cam in ('front','rear'):
            for suffix in ('_imu','_host','_end'):
                k=cam+suffix
                require(x[k]==int(r[k+'_ns']),'clock')
            require(abs(x[cam]-float(r[cam+'_deg']))<1e-8,'rotation')
        require(abs(x['mean']-r['residual_deg'])<1e-8 and x['ready_host']==r['available_ns'],'support')
    return len(packets)

def report(stats):
    lines=['|条件|轮次|等待|错误建议|复核通过的原交接|首个有效建议前重读次数|',
           '|---|---:|---:|---:|---:|---:|']
    for s in stats:
        lines.append('|{case}|{rounds}|{holds}|{false_go}|{grant}/{eligible}|{retries}|'.format(**s))
    return """# 首站复核与双摄惯导统一收包时钟

**当前转动样本无法提供连续两秒的定位证据。** 叠加实录的 510 轮均等待，最长连续通过 600 ms。历史转动与模拟首站分属不同场景，这个结果只说明现有数据在此规则下的证据覆盖。尚缺同机静止读牌、地图变更与交接的同步实测，不能推断真机成功率。

## 输入与时钟

从原包重新解出 IMU 四元数，沿用冻结的双摄光流增量、逐帧板时和主机收包记录，复算 884 个历史姿态窗。板时各加 11 ms 后分别插值，双摄均取窗末 IMU 航向减视觉预测，有符号均值记为 residual_deg。D 场 296 个约一秒的滑窗内，均值均未超 1.5°，只有 67 窗满足双摄互差 ≤0.6°，最长连续 7 个点，按名义 100 ms 周期跨度 600 ms。滑窗重叠，separate 为 1 的 34 窗互不重叠，仍同属一次采集。

[复核时差](复核时差.csv)中的 ready_ms 为四项齐备时刻减两路插值所需 IMU 中较晚的主机收包时刻。四项包括两个末帧和两路插值末态 IMU。rear_delay_ms、front_delay_ms 各自相对本路 IMU，alignment_ms 为两帧均到齐后仍需等 IMU 的时间。delay20_ms 向上取整至下一个可用时隙。296 窗的中位 98.94 ms，P95 为 103.18 ms，232 窗落在 100 ms，64 窗落在 120 ms。34 窗子集有 29 和 5 窗。这些相对量没有加上算法计算耗时，无法代表端到端、网络或电机时延。

重读 30 个仿真环境的五类首站工单，核对原记录摘要、停稳、控制量和 1,530 帧读牌像素。实录转向用于提供到包节奏和航向残差，读牌图像来自既有仿真。每单按原序编号 i，从 D 表选第 24 加 (83i 对 208 取余) 行作锚，固定后再评估。实录条件下，锚点 IMU 到齐对应首轮开始，其他时刻按主机单调时钟差平移。板时只用于计算姿态与检查时序。首站三帧和定位流共用名义 100 ms 序号，缺序留空。历史转动和模拟静止位姿没有物理对应，序号投影含相对名义周期的漂移。样本在各工单间复用。

调度每 20 ms 一次。先接收已到的四项证据，才读取相应牌面、版次与姿态。距上次证据名义采样超过 200 ms 或超差则重建连续段。预热从首轮前 2,400 ms 开始，每轮开始至提交需持续满足 2,000 ms 连续证据。首轮三帧名义时刻为 0、100、200 ms，接收龄上限 125 ms。第 400 ms 用已到地图预审，第 600 ms 同一串行服务复核现版，无回传执行延迟。默认客户端图龄和申请上行各 50 ms。图像证据未齐不得补用未来包。读牌轮间继续运行同一时钟，已有交接过程中每 20 ms 继续检查定位。若先前建议与历史出现分歧，仍回查后续轮次的局部证据，整单不计为保留原交接。没有从分歧处模拟新路线。

## 对照和代价

"""+"\n".join(lines)+"""

- measured 保留实录时序、缺口与双路残差。首次阻断因航向检查 298 轮、过期或无证据 112 轮、连续时长不足 100 轮。zero_yaw 唯独把两路残差归零，原交接仅 14 条得到复核，均属稳定地图。样本缺口包含筛选未通过的窗口，不等同于硬件断流。
- timing 是合成阳性对照。将连续表行按名义 100 ms 排列，各行保留实测四项相对收包时差，去除序号缺口和跨行漂移，两路残差归零。其余故障试验均以它为基准。若固定 100 ms 使用，1,530 次中 351 次提前。逐项向上取整共增加 7,020 ms 帧等待，均未错过 400 ms 预审，不产生额外工单耗时。该总和不可当作串行任务延迟。
- lag100 与 lag101 分别将预审地图图龄设为 100 和 101 ms，link200 与 link201 调整上行。边界值仍可用，多 1 ms 全等待。原工单含稳定、晚闭、短时闭合重开、地图停止刷新、长时闭合重开，原记录 118 单有交接可复查。
- late_image 将第二帧后摄延后 40 ms，loss 仅丢该次融合结果。两者都使首次有效建议前的重读由 210 次升至 330 次，60 单在 2,600 ms 后才获得非等待建议，相对同组基线 1,000 ms 增加 1,600 ms。frame_loss 丢单张源图，涉及该图的 11 个一秒窗均不可用，仅 30 单在 3,400 ms 后复得建议。原记录没有额外尝试的工单不外插。
- outage 与 imu 分别从第 300 ms 起缺一摄和一侧插值支持。bias_plus、bias_minus 在第 200 ms 起双摄共同偏离参考 ±1.51°，disagree 仅一摄偏离 0.61°。follow_loss 从第 600 ms 起丢结果。follow_4200 从 4,200 ms 起丢结果，此时 510 轮建议均已给出且与原记录一致，后续撤回 58 单交接支持，余 60 单的交接早已结束。
- 最后五项只在稳定地图的 30 单上测试。假设第 560 ms 封路，shown 当刻可见，hidden 漏报，report_late 至 620 ms 才上报，后两种均有 30 条错误通行。watermark 假设权威源只确认到 540 ms，拒绝将心跳当作新观测。shared_bias 假设视觉与 IMU 同有 2° 绝对偏差，彼此残差仍为零，独立事后评分判为错误。当前观测无法识别这类共同偏差。需单独核验地图源覆盖和外部位姿。

[统计](分组.csv) · [工单](工单.csv) · [每轮接收和使用时刻](逐轮.csv) · [复算摘要](复算.json)

表中等待包括原本应等待的轮次。首个有效建议为首次非等待，重读只计该建议前及该轮实际出现的后续读牌尝试，若始终等待计到原记录末轮。错误建议以原记录或注入真值事后判断。所有交接数反映旧记录在对应假设下仍获支持的次数，含漏报时错误保留的交接。没有新增独立实机试验、环境、运动许可或策略训练。
"""

def build(folder):
    rows=delay_rows()
    count=check_source(rows)
    jobs,reviews,stats=matrix(rows)
    lookup={r['case']:r for r in stats}
    require(lookup['measured']['peak_ms']==600 and lookup['measured']['holds']==510,'raw')
    require(lookup['timing']['early100']==351 and lookup['timing']['grant']==118,'clock')
    require(lookup['follow_4200']['grant']==60 and lookup['zero_yaw']['grant']==14,'handoff')
    require(all(r['false_go']==r['false_grant']==(30 if r['case'] in
                ('hidden','shared_bias','report_late') else 0) for r in stats),'counterexamples')
    verified=0
    reasons=Counter()
    for r in reviews:
        def parts(k):return [int(t) for t in r[k].split(',') if t]
        caps,received,used=map(parts,('captures_ms','arrivals_ns','used_ms'))
        require(len(caps)==len(received)==len(used)==r['frames'],'count')
        for cap,arrival,at in zip(caps,received,used):
            require(cap*M<=arrival<=at*M and (at-20)*M<arrival,'future evidence')
            verified+=1
        if r['case']=='measured':reasons[r['reason']]+=1
    meta=dict(offline=True,history=count,source_D=len(rows),jobs=len(jobs),rounds=len(reviews),
              conditions=len(stats),uses=verified,early_reads=0,measured_reasons=reasons)
    folder.mkdir()
    for name,items in [('复核时差',rows),('工单',jobs),('逐轮',reviews),('分组',stats)]:
        dump(folder/(name+'.csv'),items)
    (folder/'报告.md').write_text(report(stats))
    (folder/'复算.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    require(sha(folder/'复核时差.csv')=='4b10d86bf181e01e606870159fa143d9e1648f4c5950679a0c79aae35b9bef9b','preview')
    for p in folder.iterdir():b.inspect_sim(p)
    print(meta)
    return {p.name:sha(p) for p in folder.iterdir()}

def main():
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    target=HOME/'正式'
    with TemporaryDirectory(dir=HOME) as tmp:
        pending=Path(tmp)/'build'
        actual=build(pending)
        if args.verify:
            require(actual=={p.name:sha(p) for p in target.iterdir()},'verification')
        else:
            require(not target.exists(),'already sealed')
            pending.rename(target)
    print('verified' if args.verify else 'built')
if __name__=='__main__':
    main()
