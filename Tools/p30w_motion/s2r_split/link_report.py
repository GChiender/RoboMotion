"""Prepare reproducible observations for independent review of the two image paths."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .link_run import save

ROOT=Path(__file__).resolve().parents[3]
LEGACY=ROOT/'unit_tests/task_p30w_s2r_isolation/main/实测/整场.csv'
PIN='3bdedfe00738aca542b0161fe9b18941baf1de5cdf9d79f2868194ed64a48755'

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def build(root):
    def rows(k):return read(root/(k+'.csv'))
    pairs=rows('D双摄')
    b=rows('B逐帧')
    scope=pairs[7:]
    udp=[p for p in scope if p['udp_age_lb']]
    delta=[int(p['udp_age_lb'])-int(p['old_age']) for p in udp]
    drift=[int(p['front_probe'])-int(p['front_tx']) for p in udp]
    groups=[]
    def describe(name,values):
        a=np.asarray(values)
        levels=np.percentile(a,[0,5,50,95,99,100])/1e6
        groups.append(dict(group=name,n=len(a),negative=int((a<0).sum()),equal=int((a==0).sum()),
                           **dict(zip(('min','p05','median','p95','p99','max'),levels))))
    for epoch in (1,2,28):
        r=[x for x in b if int(x['epoch'])==epoch and int(x['seq'])>=7]
        describe('B'+str(epoch)+'_tx',[int(x['tx']) for x in r if x['tx']])
    for side in ('front','rear'):
        for k in ('tx','probe','lb'):
            tag=side+'_'+k
            describe('D_'+tag,[int(x[tag]) for x in scope if x[tag]])
        describe('D_'+side+'_estimate_minus_floor',
                 [int(p[side+'_tx'])-int(p[side+'_lb']) for p in udp])
    describe('D_old_age_minus_udp_lb',[-x for x in delta])
    describe('D_rx_gap',[int(p['rx_diff']) for p in scope])
    describe('D_probe_minus_old',drift)
    plan=rows('拆分15Hz')
    if hashlib.sha256(LEGACY.read_bytes()).hexdigest()!=PIN:raise ValueError('timed reference')
    reference=read(LEGACY)
    if len(reference)!=len(plan)+8:raise ValueError('reference size')
    peaks=[]
    for x,r in zip(plan,reference[8:],strict=True):
        if not (x['image_seq']==r['seq'] and x['k']==r['index'] and
                int(x['old'])-int(plan[0]['old'])==int(r['due_ns'])):raise ValueError('due time')
        if x['d_seq']=='2775':
            peaks.append(dict(**x,due_ns=r['due_ns'],finished_ns=r['finish_ns']))
    save(root/'重放定位.csv',peaks)
    for k in ('change','lead','split_gap','rear_gap','front_gap'):
        describe('15Hz_'+k,[int(p[k]) for p in plan if p[k]])
    save(root/'分布ms.csv',groups)
    summary=dict(pairs=len(pairs),warm=7,normal=len(scope),udp=len(udp),first=udp[0]['seq'],
                 last=udp[-1]['seq'],old_too_early=sum(z>0 for z in delta),
                 max_early_ns=max(delta),max_early_seq=udp[delta.index(max(delta))]['seq'],
                 earlier_probe=sum(z<0 for z in drift),later_probe=sum(z>0 for z in drift),
                 conditional_250ms_fails=[x['seq'] for x in udp if int(x['udp_age_lb'])>250000000],
                 legacy_timing=str(LEGACY.relative_to(ROOT)),legacy_sha256=PIN)
    (root/'交叉复核.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    table=[]
    for v in groups:
        if v['group'] in ('B1_tx','B2_tx','B28_tx','D_front_tx','D_rear_tx','D_front_lb','D_rear_lb','D_probe_minus_old'):
            table.append('|'+v['group']+'|'+str(v['n'])+'|'+'|'.join(f'{v[k]:.3f}' for k in ('min','median','p95','max'))+'|')
    distribution='\n'.join(table)
    doc=f"""# P30W 两台相机何时各自可用

**D 场第 2775 对主要慢在 video0 出队之后。** 主机先读完 video2，53.645574 ms 后读完 video0。板端相差 9.200042 ms 才出队，按等速时钟推算，后一路从出队到收齐额外慢了 44.445532 ms。同期主采集确实长时间收不到遥测，同一批载荷经定向 UDP 仍在到达。只能定位到接收路径差异，缺少视频链路逐包时标，无法区分网络重传、进程调度或缓冲等待。

[两侧逐对时标](D双摄.csv) · [主采集空档](2775主遥测.csv) · [同包比对](2775载荷对照.csv) · [全部窗口](双路间收包.csv) · [15 Hz 假设](拆分15Hz.csv) · [两次复用](重放定位.csv) · [分布](分布ms.csv)

## 一次实录被重放两次

|15 Hz 下标|D 时序|B 前路周期号|计时 JPEG 号|前图可提前 ms|两图收齐变化 ms|
|---:|---:|---:|---:|---:|---:|
|2768|2775|401|1940|53.671199|0|
|8062|2775|705|1933|53.644824|0|

旧版 8,074 次计划到达与已封存的整场时标逐项相同。两处尖峰引用同一条 D 时序，但配给不同的图像和 B 周期，不能当作两次独立网络事件。拆开后仍需等待最后一张。若做流水线，前图解码和特征可先排队，不能把提前量当成双侧终判收益。

## 原始到达和可利用信息

D 场两份原件均为相机各自目录的 0000005.jsonl 第 384 行。按既有推断，video2 为前路，video0 为后路，缺少安装外参。定位依据是节点和 USB 端口。下表是单调时钟整数 ns。前两列在主板，第三列在主机。

|相机|驱动标时 V|板端取帧后打点 Q|主机收齐 JPEG 的 H|字节|
|---|---:|---:|---:|---:|
|video2|3001072139000|3001172435430|12841805499645|137624|
|video0|3001081324000|3001181635472|12841859145219|133058|

原始程序 board_uvc.py 先取缓冲、打点，再复制和输出。record_uvc.py 两个线程分别读到完整 JPEG 才给 H，之后才写盘。时差包括复制、排队、传输和主机读取，无法单独提取网卡时延。无包头到达或曝光完成的独立时刻。若主机与主板时率比处于 0.99 到 1.01，后路多耗时的区间是 43.914387 到 44.987407 ms。比较同机间隔，无需直接相减两个时钟的原值。

此前整场工作站回放中，前图解码完成于后图收齐前 49.172635 ms，但首个单侧结果在后图收齐后 51.453197 ms，整对终判再晚至 90.728769 ms。前图像素可以先处理，当时没有可提前交付的正告警。这里复查原有计时，未运行 GPU。

## 同一时间的两条遥测路径

在 53.645574 ms 的开区间内，定向 UDP 由内核和应用时标分别找到同样的 67 个包。内核相邻到包最大间隔 9.483748 ms。逐个对照定向第 26 个、主记录第 15 个分片，67 个包的主题、板时与原始载荷全部相同。

|主采集话题|最长收包间隔 ms|对应板端发布间隔 ms|
|---|---:|---:|
|IMU|48.480460|5.001791|
|关节反馈|44.816364|2.003459|
|MIT|48.050133|2.002875|

主三路从前图收齐后 4.628202 至 49.392281 ms 共同无收包，长 44.764079 ms。D 序号 7 起共有 5,292 个主遥测完全覆盖的两图间窗口，次长仅 14.235119 ms。空档期间定向仍收到 56 包，同一载荷在主记录中晚到 7.831 至 42.722 ms，中位 26.576 ms，41 包晚于 20 ms。证据支持同期主路径积压。整机网络中断、图像和主遥测是否共享同一个拥塞点均无法据此确认。

## 用另一套时标核查传输估计

对于 D 场每一侧，独立文件「定向遥测实录/接收边沿.bin」记录板端发 UDP 前的单调回调时刻 q 和电脑单调接收时刻 h。取 q 不早于 Q 前两秒且 h 不晚于该图 H 的包。假设主机时钟至多比板端快 1%，每个已收包都给出延迟下界。取非负最大值

`L = max(0, max(q − Q + floor((H − h) × 100 / 101)))`。

即使回调发生在出队之后，只要该包先于该图收齐，依然有效。依据是回调不会晚于自身收包，保留达到最大值的原始行号。没有独立时率标定，不能把条件下界读成绝对真值或安全上界。另取两图较早出队前两秒、两图较早收齐前已收到的 UDP 包，按同速且最小链路耗时为零估计主机减板端的偏移。两图使用同一偏移，此项记为 probe。

|序号|前估计|前下界|后估计|后下界|后 probe|收齐时差|
|---|---:|---:|---:|---:|---:|---:|
|2774|13.127|13.061|17.901|17.697|18.126|13.926|
|2775|12.875|12.779|57.321|57.275|57.567|53.646|
|2776|13.043|12.995|18.023|17.835|18.275|14.223|

单位 ms。2775 收齐时，上一对最早驱动标时距此至少 266.784517 ms，计入 0.002479 ms 转换余量为 266.786996 ms。原估计 266.832593 ms，只比条件下界多 0.045597 ms。同对两摄互证的较松下界为 253.426338 ms，原先的超时结论成立。两图到齐即发布也无法接上这次 250 ms 的时限。

D 的 UDP 与两路出队共同覆盖序号 1500 至 5299，共 3,800 对。仅看单侧，前路 1,301 对、后路 1,103 对的旧映射比各自下界早。两路都收到的原估计有 1,103 对的收齐时刻比独立下界还早，最差为 3305 号早 5.336537 ms。同速 probe 比原估计晚 3,587 对，中位晚 0.210 ms。**原估计没有全局保守性。** 不能将这个最大差作为必然覆盖下一段的固定保护量。

## 输入如何复用

|条件|可估帧数或对数|最小 ms|中位 ms|P95 ms|最大 ms|
|---|---:|---:|---:|---:|---:|
{distribution}

[B 逐帧](B逐帧.csv)和[D 逐帧](D逐帧.csv)均保留原始序号。上表按序号 7 起。B1 仅 video2 在 640×480、30 Hz 实际出图，27 次 video0 格式事件无图。B2 与 B28 为各自重开后的 10 Hz 记录，不按同序号拼双摄。B 排除未封口主分片，后两路各有 138 张图不具备完整主时钟锚点，保留空值。B 没有独立 UDP 边沿。D 场两路 1280×720、10 Hz，常规段 5,294 对中有 38 对后路先收齐。上表不代表 15 Hz 双摄实测速率。

1. 单侧原估计 s 取板端图像墙钟时间加最近两秒内主端各遥测流的最小「主机单调收包减板端发布墙钟」，与 H 减出队耗时择早。只纳入板端发布不晚于图像且主机收包不晚于 H 的包。D 全部 10,602 帧及 5,301 对均与原测一致。单侧出队后估计是 H − s − (Q − V)。
2. D双摄表的 front、rear 对应 video2、video0。用每对较早的 s 减较早的 V 得共同偏移。各侧 tx 取 H 减该偏移再减 Q。保留旧整对收齐图龄和两图 H 之差。两个 tx 都为正。这个整对估算是事后映射，在线只能在本侧完整到达后开始处理。lb 是独立条件下界，未覆盖留空。
3. 拆分15Hz 表中，qf、qr 用 B 的实际周期与相邻帧出队耗时叠加 D 的摄像头相位差。rf、rr 各加对应 D 侧 tx，取较晚者为 join。旧到达 old 把整对剩余耗时统一加到较晚出队上。新旧交付起点相同 7,978 次，早 72 次，晚 24 次，变动范围 −9.231 至 +4.137 ms。39 次后摄先到。差别来自出队相位的重新组合，必须保留各侧顺序，无法预测未来谁先到。以上为确定性时钟假设，未实测新的帧率或改造后的吞吐。

[时标范围和版本](交叉复核.json) · [来源散列](来源.json) · [原包窗口](2775核验.json)
"""
    (root/'报告.md').write_text(doc)

if __name__=='__main__':build(Path(sys.argv[1]))
