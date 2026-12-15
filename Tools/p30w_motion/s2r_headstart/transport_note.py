"""Verify application arrival semantics and publish a deterministic CPU and clock report."""
from pathlib import Path
import json,sys
from .transport_bench import read,CAM,sha,require

PINS={'程序/record_uvc.py':'fe9e19468ee02e7b012bd34f3d33d4aedfcaa1a075c181203d3f41dc26e8c289',
      'video0/events.jsonl':'d085afabea17d13633b4f12db226af4d77d53cedb717b22884c6d11b88b1202c',
      'video2/events.jsonl':'c9589489d5bf0f449569ebcfbc12c5be0c25a971711cbc53c38d0e9798a56b09'}

def journal(entries):
    return [x['event'] for x in entries]==['format','stream_end','recording_stopped'] and all(x['epoch']==1 for x in entries)

def evidence():
    for name,digest in PINS.items():
        source=CAM/name
        require(sha(source)==digest,'collector provenance')
        if name.endswith('.jsonl'):
            records=list(map(json.loads,source.read_text().splitlines()))
            require(journal(records) and records[0]['fps_num']==10 and records[0]['fps_den']==1,'recording continuity')

def run(folder):
    evidence()
    m=read(folder/'耗时ms.csv')
    index={(r['kind'],r['arm'],r['metric']):r for r in m}
    meta=json.loads((folder/'测量复核.json').read_text())
    lines=[]
    stats={}
    for kind in 'DHU':
        def val(a,k):return index[kind,a,k]
        def fmt(a,k='service',item='median'):
            return f"{float(val(a,k)[item]):.3f}" if (kind,a,k) in index else '—'
        c=val('C','earlier_done')
        change=val('both','B_minus_C')
        stats[kind]={'trials_each':int(c['n']),'early_prepared':int(c['positive']),
                     'paired_gain_ms':float(change['median']),'C_faster':int(change['positive'])}
        lines.append(f"|{kind}|{c['n']}|{fmt('A')}|{fmt('B')}|{fmt('C')}|{fmt('C',item='p95')}|"
                     f"{c['positive']}|{change['positive']}|{fmt('both','B_minus_C')}|"
                     f"{fmt('0','B_minus_C')} / {fmt('1','B_minus_C')}|{fmt('both','A_minus_B')}|")
    table='\n'.join(lines)
    result=dict(archive_pairs=5301,archive_views=10602,decoded_early=5264,early_with_previous_clear=5203,
                filtered_early=5103,bracket_both_visible=5300,udp_visible_views=7600,
                high_clock_pairs=8074,positive_idle=[5219,5268],clock_floor_later=1111,
                cpu=stats,meta=meta,collector_files=PINS,training=False,inference=False,robot=False,network=False,
                live_measurement=False,simulation=False,tests=30,historical_regression=18)
    (folder/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    comparisons=read(folder/'同图比较.csv')
    work=read(folder/'工作站逐对.csv')
    gaps=[]
    for k in (2768,2769,6928,8062,8063):
        table_rows=[r for r in comparisons if r['kind']=='U' and int(r['source'])==k]
        delta=' / '.join(f"{int(x['B_minus_C'])/1e6:+.3f}" for x in table_rows)
        gaps.append(f"|{k+7}|{table_rows[0]['image']}|{delta}|")
    points='\n'.join(gaps)
    rear=[x for x in work if x['kind']=='D' and x['arm']=='C' and x['first']=='video0']
    def q(kind,k):return f"{float(index[kind,'C',k]['p95']):.3f}"
    text=f"""# P30W 单侧图像可以先解码，整对准备还要等后到侧

D 场的采集进程已经具备先取一张完整图的条件。旧回放在 5,301 对中的 5,264 对提前解完首张，但整对到齐前没有一次给出识别结果。新测的主要收益来自两侧并行准备。仅改变提交时刻，D 场同图差中位为 {stats['D']['paired_gain_ms']:.3f} ms，在更保守的高频时刻下为 {stats['U']['paired_gain_ms']:.3f} ms。不能据此认为 15 Hz 的三次超期已经解决。

## 从收图到判定的时钟

D 场归档的 record_uvc.py 在两个线程分别读到完整 JPEG 后立即取 host_rx_mono_ns，先于帧标记检查、写文件和索引。因此可在接收线程交给内存队列，仍要核验帧。轮询文件何时能看到图像没有记录。两路各一次 10 Hz 格式声明，同一拍摄周期内无 sequence_gap 或 frame_flagged，结束时均有 stream_end 和 recording_stopped。两路 0–5300 齐全，10,602 个图像摘要无重复。序号连续不能排除曝光间断。0 到 1 的两路 V4L2 间隔分别为 1,396.020 和 1,396.185 ms，原记录保留该异常。其余均小于 150 ms。

D逐对.csv 和 D侧别.csv 按接收单调时钟检查旧工作站回放。板端、V4L2、接收时钟分列，时长默认 ns。收包是实录，提交、排队、解码、识别和完成是历史工作站按接收时刻重放的实测，无法还原现场并发的 CPU 负载。

- 本对先到距上对收齐最短 46.442 ms，中位 86.510 ms。整对间隔最短 60.665 ms，中位 100.061 ms。按侧从提交到开始中位 0.023 ms、P95 0.148 ms，解码区间中位 2.256 ms、P95 4.639 ms。
- 5,296 对在另一张到前开始解码。前摄 video2 先到的 5,263 对中 5,247 对提前解完，后摄 video0 先到的 38 对中仅 17 对提前解完。37 次赶不上第二张到达，但没有一次晚于第二张解码完成。两张解完距收齐中位 2.405 ms。若保持各侧耗时，仅改成同步提交，并受上一对完成约束，预计就绪推迟中位 0.074 ms、P95 0.472 ms，仅作灵敏度分析。
- 896 对在先到时上一对还没终判，62 对在收齐时仍未完成。到达差中位 13.633 ms。用收齐减去上一对完成与首张解完两者的较晚值，负值截为 0，5,203 对有余量，全样本中位 9.967 ms。再剔除首对、无效、非严格、参考未到、IMU 不包围、任一侧时钟表未匹配或等待中有故障的记录，保留 5,103 个正窗口。其余计 0 后全样本中位 9.914 ms。窗口只有空闲时间的含义。
- 等待期间 46 对遇到遥测故障事件。D2775 首张早 49.173 ms 解完，等待中有 3 个事件，原记录判定超龄。严检和原判同时合格的有 5,294 对。异常编号 0、1、2775、3681、4481、5299、5300 均保留。

## IMU 的可见性

对每路在相机板时之前且接收时刻前到达的最后一条 IMU、关节反馈、MIT 指令逐项复核，所选参考在首张到达时都已收到。由离线记录回查，两张的 IMU 前后样本都已到齐且跨度不超过 10 ms 的有 5,300 对，末对越界。可用右端样本比首张至少早 50.453 ms 到达。收到首张时尚不知道第二张的真实板时，不提前确定其插值，也不能跳过遥测连续性检查。原逐帧对齐表 10,547 张匹配，53 张有 IMU 缺口，2 张越界。时间包围无法覆盖原质量判定。

定向 UDP 覆盖的 3,800 对中，两侧都可用独立 IMU 前后样本核对。按同一板时比对，主路 IMU 到达在 6,896 张中更晚，704 张中更早，差中位 +0.386 ms。按图像侧计数，不能当作独立网络样本。

## 15 Hz 时钟投影和上一对阻塞

高频对照.csv 逐项核对上一轮 8,074 行实测处理时长。H 使用原分路计划。U 先把低于各侧可用 UDP 时延下界的估计向后移，若收齐仍早于原整对计划则两侧一起后移。U 有 1,111 对收齐晚于原整对计划，最多晚 5.337 ms。U 的上对收齐到本对首张最小 14.501 ms，中位 54.166 ms。后摄先到 39 对。以上使用投影时刻，不代表新增实拍。

只看首张到达和上一对终判均已满足的时间，尚未扣解码。D 有 5,239 个正窗口，全样本中位 13.223 ms。H 有 5,219 个，中位 2.023 ms。U 有 5,268 个，中位 2.169 ms。上一对沿用历史完成时刻，未重新调度设备。U 推迟收齐可使窗口变大，也同时消耗截止时间。

原计划 2776、6935、8070 分别超期 15.117、1.688、10.999 ms。2776 和 8070 的解码结束还需等前一对特征约 30.239、30.457 ms。即使允许原解码耗时全部提前，最多提前到首张到达，并把前一对可提前量传给被阻塞的下一对，仅改变解码时刻的乐观余量分别为 −12.156、+0.741、−8.102 ms。即便 6935 也需要复测。此计算保持原设备阶段和截止时刻，未把 U 投影混入原时限判定。

## 新测 CPU 同图比较

A 收齐再并行解码，统一串行缩放、镜像。B 收齐后两线程各自完成一侧。C 和 B 的运算一致，每侧按本侧到达提交。每种方案各预热四对，预读压缩包，解码和压缩包摘要、576×320 区域缩放及连续内存镜像均在提交后。计时至两侧输入都可取，像素摘要随后计算，可能占用下一对调度时间。两工作线程和协调线程限 CPU 28、29，OpenCV 每次一个线程，禁用 GPU。D 和 H 按 ABCCBA，U 按 BCCB。D 取 2750–2829、4473–5048。H 和 U 的 k 取 2712–2791、6879–6958、7992–8071，专看已有异常附近，不估整场比例。各窗起点归零，窗口间不继承排队。

每组均以收齐到两侧准备完成的时间计，单位 ms。列 A、B、C 是中位数。差值先逐图相减再取中位数，正值表示后一个方案较快。提前是指 C 在收齐前已备好首侧。两轮是两种执行顺序。

|时钟|每组对数|A|B|C|C P95|提前|C 快于 B|B−C|两轮 B−C|A−B|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

D 的 C 组后摄先到仅 {len(rear)} 次，其中 {sum(int(r['earlier_done'])>0 for r in rear)} 次提前准备完。D、H、U 后到侧提交后等待开始的 P95 分别为 {q('D','late_queue')}、{q('H','late_queue')}、{q('U','late_queue')} ms。两侧都未被舍弃。D 的 C 组最慢一对为 {float(index["D","C","service"]["max"]):.3f} ms，B 组为 {float(index["D","B","service"]["max"]):.3f} ms，提前处理不保证最慢一对变快。下面列 U 的同图差值，保留两轮及负值。

|高频序号|D 图像序号|两轮 B−C，ms|
|---|---:|---:|
{points}

测量目录保留每侧预定、提交、开始、解码、准备、汇合、完成时刻与像素摘要。工作站逐对.csv 包含排队分解，同图比较.csv 保留逐次差，耗时ms.csv 汇总。{meta['records']:,} 次双图准备共用 {meta['views']:,} 张不同 JPEG，三种输入的联合摘要在各调度间一致。高频使用的图像序号和传输序号分列。

本试验不执行模型。镜像在这里计入 CPU，实际推理流程可以在设备上做。不能将上述差值直接扣减历史推理耗时或推断识别一致性。下一次端到端对照应让接收线程记录完整包、校验和提交三个时刻，保留收齐、上一对设备释放、首个结果与双侧终判。只改一项调度，原截止时间、逐侧判定、遥测与序号门槛均保持，按两种顺序复测。
"""
    (folder/'报告.md').write_text(text)

if __name__=='__main__':run(Path(sys.argv[1]))
