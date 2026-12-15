"""Summarize per-open-segment contrasts. Physical root cause remains unresolved."""
from collections import Counter
from .periodic import MS
from s2r_newaisle.texture_run import require


def summary(data):
    segments=data['各段']
    periods=data['周期']
    pairs=data['邻域']
    totals={k:{field:sum(z[field] or 0 for z in segments if z['lane']==k)
                for field in ('samples','board_bad','host_bad','heartbeat_bad','state_nonzero')}
            for k in ('imu','state','target')}
    require(sum(t['samples'] for t in totals.values())==19996449 and not totals['target']['heartbeat_bad']
            and not totals['state']['state_nonzero'],'native totals or counters')
    lines=[]
    for k in ('imu','target'):
        for group in ('expanded','development','other'):
            p=[x for x in periods if x['group']==group and x['channel']==k]
            lines.append(dict(channel=k,group=group,n=len(p),packets=dict(Counter(x['packets'] for x in p)),
                max_period_error_ns=max(abs(x['period_error']) for x in p),
                max_cumulative_error_ns=max(abs(x['cumulative_error']) for x in p)))
    contrasts={}
    for trigger in ('imu','target'):
        for k in totals:
            q=[x for x in pairs if x['channel']==trigger and x['lane']==k]
            require(len(q)==totals[trigger]['board_bad'],'coverage')
            contrasts[trigger+'_'+k]={}
            for field in ['board_gap','next_board','host_gap','host_offset','board_offset','within_board_gap',
                          'delta_host_minus_board','longest_rx_gap']:
                v=[x[field] for x in q]
                contrasts[trigger+'_'+k][field]=[min(v),max(v)]
    require(contrasts['imu_state']['board_gap'][0]>26*MS and contrasts['imu_target']['board_gap'][1]<4*MS
        and len({(x['span'],x['ordinal_at_gap']) for x in pairs if x['channel']=='imu' and x['lane']=='state'})==113,
        'one-to-one alignment')
    return dict(totals=totals,periods=lines,contrast=contrasts)


def describe(x):
    out=['''# P30W 两种周期性数据间隔

**IMU 和关节反馈共同出现约 146.76 秒的周期，MIT 下发另有约 120.71 秒的周期。** 单纯的主机收包变慢不能解释板端标时的变化。现有证据也不支持把它们合并为整机停顿。两个周期均保留为异常，不能据此插值、补写时间或放宽原有限制。

## 从原始消息复核

本机 P30W-C0-HW0D3 共 7 场、837 个压缩分片、11 个连接段，合计 19,996,449 条三路消息。按传输起止记录切段，不跨重连做差。按原阈值标记 IMU 板时相邻差超过 10 ms、反馈或 MIT 板时相邻差超过 4 ms、主机同路接收相邻差超过 20 ms。未读原触发日志。以原 URDF 摘要和会话设备字段校验。开关机状态不从段间空白推断。

|流|原始消息|板时间隔异常|主机收包间隔异常|
|---|---:|---:|---:|''']
    for k,z in x['totals'].items():
        out.append(f"| {k} | {z['samples']:,} | {z['board_bad']} | {z['host_bad']} |")
    out.append('''
两列异常可能来自同一时间窗中的不同数据包，不可相加当独立故障。MIT 消息的 16 项心跳一致，在每段内全程按模 200 递增。未见跳号，但无法排除恰丢整圈、发送前漏发或缓存行为。反馈的 16 项 heart 全部为零，IMU 消息无独立计数器，后两者只提供观测顺序和原件行号。时标字段与 IMU 三个传感子时标均核过。见 [来源](来源.csv)、[分段](各段.csv)、[事件](事件.csv)。

## 时间域和跨缺口标记

事件表主键为 span、channel、order。span 由来源字母和从 1 起的连接段号组成。board 和 previous_board 分别为后一包与前一包的板端消息时间戳，host 和 previous_host 为同两包的主机单调收包时间。两域均用整数纳秒，不可直接相减推断网络延迟。按同场同段同通道比对 `(previous_board, board)` 内缺失的采样。需要差分的边沿若跨过任一空档，单列未验证。主机时限问题另查 [收包间隔](收包间隔.csv)，同表结构但 order 独立。切勿删除原样本。邻域表另加 lane 标识实测通道，ordinal 为触发包段内序位，ordinal_at_gap 是相邻通道的序位。before_shard、before_line 和 shard、line 对应来源目录 raw 下的六位压缩分片号与从 1 起的行号。各段表 start、end 为主机单调连接区间，first_ns、last_ns 为板端消息时间。邻域表 window_start、window_end 是相对触发包主机时刻的偏移。

## 固定周期复查

以每个连接段首个板时异常为原点，只比较同段后续事件。逐周期误差是本次与上次之差减去固定周期，累计误差是本次距首个事件的时间减周期数乘以固定周期。IMU 从既有线索取 146.760 s，MIT 的 120.709 s 为本轮探索值。原 C1 的局部数据与 D 已参与线索发现。其余 A、B、静态和前检只用于跨记录对照，其中只有 A、B 给出可计数的 IMU 复发间隔。MIT 候选见过本轮数据。跨记录未封存，未验证独立开机。首个事件前和末次事件后的截断时长见分段表。

|流|样本|相邻事件数|间隔内记录数与次数|单次最大绝对误差 ms|累计最大绝对误差 ms|
|---|---|---:|---|---:|---:|''')
    labels={'expanded':'C 全段','development':'D','other':'其余各场'}
    for z in x['periods']:
        counts='、'.join(f'{k} 条 × {n}' for k,n in z['packets'].items())
        out.append(f"| {z['channel']} | {labels[z['group']]} | {z['n']} | {counts} | {z['max_period_error_ns']/MS:.6f} | {z['max_cumulative_error_ns']/MS:.6f} |")
    out.append('''
[逐次预测](周期.csv)保留单次及累计误差。IMU 共 104 个周期，其中 103 次相隔 29,349 条，C1 第 38 个事件相隔 29,350 条。MIT 的 128 个周期均相隔 60,348 条。这个规律可以安排诊断记录窗口，不能预测每场首个事件，不能保证未来重现。

## 中断时另两路还在做什么

以事件后第一包的主机接收时刻为中心，在各路 ±50 ms 内找最大板时间隔和最大收包间隔，分别记录。另按两包之间严格开区间统计其他路板时，检查窗口前后一秒主机与板端时间差的变化。见 [逐事件邻域](邻域.csv)。

- 113 个 IMU 间隔为 23.030–27.888 ms，均有对应的反馈长间隔 26.778–28.665 ms，反馈异常后的第一包板时晚于 IMU 约 0.181–0.429 ms。另有 5 个反馈异常未配对。每个 IMU 长间隔内仍有 11–14 个 MIT 时标。下一对 IMU 样本仅隔 0.014–0.284 ms。
- 137 个 MIT 长间隔为 15.701–18.372 ms。每个间隔内另有 3–4 个 IMU、7–9 个反馈时标。MIT 接下来一包仅隔 0.067–0.203 ms。长间隔后短时集中发布与独立发送通道受阻相符，但不能确认是哪一个线程在等，也无法从消息证明执行器按时执行。
- D 的第二到第三个 IMU 异常板时相隔 146.758756 s，主机相隔 146.337793 s。核查同一时刻后第一张前摄原帧，主机接收减板端相机单调时钟的差值同期也改变 −421.781 ms，而板端和主机各自墙钟减单调时钟仅变化不到 1 μs。见 [双摄原时标](跨钟.csv)。该长窗跨机偏移会扭曲主机周期。仅凭接收时标无法拆开相对钟速、时间校正和传输变化。

## 可验证的原因

[本机配置及行号](本机配置.csv)取自本台原始主板归档。三路桥接键配置均指向 client_shm，传输优化池为 67,108,864 字节。对应发布实现调用 alloc_gc_defrag_blocking。若假设两组各自独占等大池，以每周期 MIT 60,348 包、反馈 73,368 包与 IMU 29,349 包计，按实际载荷 1098、842、132 字节折算，填满一池还需要平均每包约 14.03 和 14.20 字节额外开销。这是由观测反推的数值，未测得实际分配步长、池拓扑和回收调用，不能当成根因证明。

下次优先同时记录发布前后单调时钟、共享内存池标识与剩余字节、分配和回收的开始结束、原始硬件采样序号、主机收包和控制器实收。核查两段时长是否分别与同一池耗尽紧邻。若分配路径无阻塞，转查相应发布线程调度和驱动队列。仍需独立时间基准。此次只读本地归档，无真机、无训练或仿真放行。上一级执行 `./replay.sh verify` 重算。
''')
    return '\n'.join(out)
