"""Report all warning opportunities, including unobservable cold starts."""
from statistics import median
from .clock import CADENCE, MS, KEYS, WINDOWS, overlap


def short_gaps(raw):
    rows=[]
    for s in raw:
        if s['width_ns']>10*MS:
            continue
        for t in raw:
            if t['span']==s['span'] and t['channel']=='target':
                duration=overlap((s['before_ns'],s['after_ns']),(t['before_ns'],t['after_ns']))
                if duration:
                    rows.append(dict(span=s['span'],state_order=s['order'],state_width=s['width_ns'],
                                     mit_order=t['order'],common_ns=duration))
                    break
        else:
            rows.append(dict(span=s['span'],state_order=s['order'],state_width=s['width_ns'],
                             mit_order=None,common_ns=0))
    return rows


def describe(rows,field):
    nums=[r[field]/MS for r in rows if r[field] is not None]
    return [round(v,6) for v in (min(nums),median(nums),max(nums))]


def report(models,counts,residuals,raw):
    details=[]
    repeated={}
    names={'imu':'IMU','state':'关节反馈','target':'MIT'}
    for lane in CADENCE:
        for group in ('fit','check'):
            data=[r for r in counts if r['group']==group and r['channel']==lane]
            for key in KEYS:
                for radius in WINDOWS[key]:
                    g=[r for r in data if r['axis']==key and r['radius']==radius]
                    details.append(dict(group=group,channel=lane,axis=key,radius=radius,
                        **{f:sum(r[f] for r in g) for f in ('samples','gaps','anchors','cold','hit','miss','false','cut')}))
        g=[r for r in raw if r['channel']==lane and r['width_ns']>10*MS]
        repeated[lane]=dict(events=len(g), **{f:sum(r[f] for r in g) for f in
            ('pre_post_pairs','duplicates_pre','duplicates_post','first_repeat','equal_across')},
            **{f:describe(g,f) for f in ('duplicate_dt_ns','phase_ns','post32_shift_ns','board_lead_ns','host_lead_ns')})
    def tab(group,k,key,radius):
        return next(d for d in details if d['group']==group and d['channel']==k and d['axis']==key and d['radius']==radius)

    def line(k):
        tests=[tab('check',k,key,r) for key in KEYS for r in WINDOWS[key]]
        hits=' | '.join(f"{d['hit']}/{d['false']}" for d in tests)
        first=tests[0]
        return f"| {names[k]} | {first['gaps']} | {first['cold']} | {hits} | {first['cut']} |"

    def observed(k):
        d=repeated[k]
        return (f"| {names[k]} | {d['events']} | {d['duplicates_pre']}/{d['pre_post_pairs']} | "
                f"{d['equal_across']} | {d['first_repeat']} | {d['duplicates_post']}/{d['pre_post_pairs']} | "
                f"{d['duplicate_dt_ns'][1]:.4f} | {d['post32_shift_ns'][1]:.3f} |")

    def alert(k):
        d=models[k]
        rows=[r for r in raw if r['channel']==k and r['count_error'] is not None and r['span']!='C1']
        board,host=[describe(rows,f) for f in ('board_lead_ns','host_lead_ns')]
        return (f"| {names[k]} | {d['ordinal']} | {d['previous_board']/1e9:.9f} | {d['previous_host']/1e9:.9f} | "
                f"{board[0]:.3f}–{board[2]:.3f} | {host[0]:.3f}–{host[2]:.3f} |")

    checks=[r for r in residuals if r['group']=='check']
    peak=max(checks,key=lambda r:abs(r['host_error_ns']))
    low=min([r for r in raw if r['span']!='C1' and r['host_lead_ns'] is not None],key=lambda r:r['host_lead_ns'])
    joined=short_gaps(raw)
    text="""# 何时能提前看到板端长间隔

**本台 P30W 的长间隔有规律，第一处无法依靠周期预报。** C1 外 10 个连接段有 79 处板时超限。按消息序位 ±1 条，命中 51 处，启动阶段无预报 25 处，已启动仍漏 3 处。板端时间 ±4 ms 也命中 51 处，改用主机收包时钟只命中 8 处。这里的 4 ms 是比较窗口，不代表关节延迟验收。保持原有时效与停机条件。

## 对照分母

7 场共 11 个 transport 段。由前版逐包扫描的 19,996,449 条三路消息确定全部异常及无异常的连续区间，复核原始 837 个分片压缩字节的联合摘要、设备与 URDF。分段使用同一门限，IMU 超过 10 ms，反馈和 MIT 超过 4 ms。每路首次观测到超过 10 ms 的间隔才启动周期预报。反馈较短的异常也计入漏报。只从 C1 各相邻长间隔的起点差取中位数。其余记录在前轮探索中已看过，时间先后交错，属于开发复核，未封存。C2 与 C1 同场且无复发机会。

每次收到长间隔的后一条，向前取上一条为间隔起点，发出一次预报，目标为该起点加周期。三种时标各自计算。间隔后的首次观测时刻保留为 issue，预报参数不使用下一次观测。每次重连清空锚点，每个预报最多匹配一处。错开窗口分别记一次误报和漏报。段尾未走完窗口记截尾。无事件段也列入[分段](分段.csv)。下表的成对值依次为命中数和误报数，未报数为总数减命中，含首次锚点及之前的异常。

| C1 外 | 总数 | 冷启动 | 精确序位 | ±1 条 | 板 ±1 ms | 板 ±4 ms | 主机 ±1 ms | 主机 ±4 ms | 截尾 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""" + '\n'.join(line(k) for k in CADENCE) + f"""

C1 自身有 89、89、107 次可预测的长间隔，按精确序位命中 88、75、107 次。复核段各为 15、15、21 次可预测的长间隔。反馈另有无周期的短异常。五处短异常中，A 的四处与 MIT 长间隔有实测时间交集，C1 的一处未重合，见[短间隔](短间隔.csv)。不能从交集推断同源。未把同一连接段内复发当成独立样本。

## 能提前多少

按序位预测的起点前 20 条 IMU 或 50 条反馈、MIT 取一次观测，目标提前量约 100 ms。只统计复核段中有前一个长间隔的 51 个实际起点。分别计算预警样本到间隔起点的板时差和主机收包时间差。单位见表头。主机收包提前量最短为 {low['span']} 的 {low['channel']} 第 {low['order']} 处。该值未扣除调度和处理开销，不能视作留给控制器的物理时间。

| 流 | C1 间隔条数 | 板周期 s | 主机周期 s | 板提前 ms | 收包提前 ms |
|---|---:|---:|---:|---:|---:|
""" + '\n'.join(alert(k) for k in CADENCE) + f"""

主机预报的最大绝对时差出现在 {peak['span']} 的 {peak['channel']} 第 {peak['order']} 处，实际减预测为 {peak['host_error_ns']/MS:.3f} ms。见[周期残差](周期残差.csv)与[逐窗预报](预报.csv)。ordinal 是从 1 计的段内该路记录顺序，预报对象取缺口前一条，前版事件表 ordinal 取缺口后一条，两者相差 1。未把行号当作硬件采样号。

## 长间隔后是否补齐

[原包邻域](原包邻域.csv)按板时逐项核对 368 处边界。从原分片重新解码。比较 IMU 十项、反馈 16 轴位置速度力矩、MIT 16 轴六项的原始数值字节，去掉时标、心跳等元数据。前后各取名义 40 ms 的样本对，IMU 8 对，另两路 20 对，不跨间隔。下表只汇总超过 10 ms 的 363 处。跨口重复指前末和后首相同，首对重复指后首和后次相同。各时间列为中位数。

| 流 | 长间隔 | 之前重复 | 跨口重复 | 首对重复 | 之后重复 | 首对时差 ms | 33 步超时 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + '\n'.join(observed(k) for k in CADENCE) + """

IMU 与反馈在长间隔后的第一对均完全重复，至后续窗口结束再无完全相同的相邻对。MIT 原本就有大量相同目标。每个间隔以前末帧为原点，向后走 33 个采样间距，减去向前走同样间距用时，余量仍为正。第二个紧邻包不能视为恢复了一份新观测。建议仿真注入时保留长间隔、重复值和时标压缩，保留原始观测。硬件采样、发布阻塞或控制器实际执行的原因需独立取证。

仅离线。汇总 JSON 保留训练段与复核段所有窗口、原包时间的最小值、中位数、最大值，时间数组单位 ms，原表时间单位 ns。运行上级 replay.sh verify 校验摘要并独立重取邻域。
"""
    return text,dict(windows=details,raw=repeated,small=joined)
