"""Audit the ABBA record without CUDA. No actual decisions are replaced."""
from pathlib import Path
import csv
import json
import shutil
import sys


def optimistic(first2,native,feature,total,crops):
    """Keep observed post cost, omit only the tail for crop-containing pairs."""
    if (any(type(q)!=int for q in (first2,native,feature,total,crops))
            or not (0<min(first2,native)<=max(first2,native)<=feature<=total)
            or crops<0):
        raise ValueError('invalid timing')
    return total-feature+max(first2,native) if crops else total


def run(src,out):
    from s2r_linkbudget.speed_score import f,score,ARMS,MS,require
    from s2r_linkbudget.bench_clock import evaluate,original
    meta=json.loads((src/'计算图.json').read_text())
    require(meta['sources']=={k:f.digest(Path(__file__).with_name(k)) for k in
                               ['gpu.py','gpu_grid.py','gpu_run.py']},'graph versions')
    for name,before,after in [('main',9197,6945),('aux',8809,6668)]:
        row=meta[name]
        require(row['before']==before and row['after']==after and row['fused'] is True
                and all(0<row[a]<1000 for a in ('A1','A2','B1','B2')),'graph probe')
    require(meta['extra_setup_ns']>0,'cold start')
    summary,service,paired,*_=score(src,out)
    shutil.copyfile(src/'计算图.json',out/'计算图.json')
    with (src/'逐对.csv').open() as fp:
        per=list(csv.DictReader(fp))
    p,_=original()
    timing=[]
    costs=[]
    for k,arm in enumerate(ARMS):
        batch=[row for row in per if row['arm']==arm]
        require([int(r['seq']) for r in batch]==list(range(4465,5049)),'seq')
        row=evaluate('graph',arm,batch,p)
        row['at50ms']=sum(int(x['service_ns'])<=50*MS for x in batch[8:])
        require(row['at50ms']==service[k]['under50'],'50 ms')
        timing.append(row)
        for tag in ('all','none','positive'):
            rows=[r for r in batch[8:] if tag=='all' or (int(r['crops'])>0)==(tag=='positive')]
            require(rows,'empty cohort')
            parts={key:f.at(rows,key+'_ns') for key in ['decode','first2','native','feature','service']}
            measured=parts['service']
            lower=[optimistic(*(int(r[key+'_ns']) for key in ['first2','native','feature','service']),
                                int(r['crops'])) for r in rows]
            costs.append(dict(arm=arm,cohort=tag,n=len(rows),
                first2_ms=f.dist(parts['first2'])['p50'],native_ms=f.dist(parts['native'])['p50'],
                post_ms=f.dist(measured-parts['feature'])['p50'],actual_ms=f.dist(measured)['p50'],
                best_case_ms=f.dist(lower)['p50'],actual_under50=int(sum(measured<=50*MS)),
                optimistic_under50=sum(x<=50*MS for x in lower)))
    f.save(out/'时限.csv',timing)
    f.save(out/'余量.csv',costs)
    text=report(meta,service,paired,timing,costs,summary)
    with (out/'报告.md').open('x') as fp:
        fp.write(text)
    print('processed',summary['history_checks'],summary['recommend'])


def report(meta,service,pairs,timing,costs,summary):
    verdict='两次相邻对照均通过预设的收益和等价条件。' if summary['recommend'] else '未能同时满足两次相邻对照的收益和等价条件。'
    hit=sum(r['at50ms'] for r in timing if r['arm'].startswith('splitB'))
    tools='[逐对原始时间](逐对.csv) · [逐臂统计](服务.csv) · [同图差值](配对.csv) · [图版本](计算图.json) · [判定证据](证据.json)'
    lines=['# P30W 双摄 V10 计算图实测', '', tools, '',
        f'**{verdict}** 候选两轮合计 {hit}/1152 对在 50 ms 内完成。两轮使用相同的 576 对实拍，仅作本机历史回归。',
        '', '## 计时方法', '',
        'A 沿用原来的 split 双流图。B 仅在进程内提前计算恒定的词表和几何，并把各级双线性采样与原有的加权求和融合。主图和裁剪图各有 12 处融合。不改变输入分辨率、裁剪数量、头部跟踪、检测阈值或权重。每对都进行完整终判。',
        '', '本机 RTX 4090，CPU 8–11，PyTorch 2.7.0+cu128。同期有其他任务使用 CPU 与图形上下文，计时不能外推到主板或独占 GPU。A1、B1、B2、A2 依次在同一进程运行。每臂重置跟踪，用 D4465–4472 暖机，D4473–5048 计时。从两帧 JPEG 已在内存开始，到解码、推理、跟踪、位移估计、同步和匿名摘要完成。磁盘读取、历史比对、写表及建图不在计时内。',
        '', '## 逐臂实测', '',
        '时间均为毫秒。首报仅取有初报的画面对中较早的一侧，不能作为确认通道净空的依据。最后一列为双侧与历史匿名结果一致的侧数，每臂共 1152 侧。',
        '', '|顺序|首报对数|首报 P95|终判 P50|终判 P95|最大|≤50 ms|一致侧数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in service:
        lines.append(f"|{s['arm']}|{s['alarms']}|{s['initial95']:.2f}|{s['median']:.2f}|{s['p95']:.2f}|{s['maximum']:.2f}|{s['under50']}/576|{s['direct_equal']}|")
    lines+=['', '两次比较都要求同图节省中位至少 3 ms，终判和首报 P95 均不增加，逐侧判定、详细输出摘要和裁剪数一致。时延差按 B 减 A 统计，节省量按 A 减 B。', '']
    for d in pairs:
        lines.append(f"- {d['trial']} 对 {d['ref']}，同图节省中位 {d['gain_ms']:.2f} ms，{d['faster']}/576 对缩短。终判 P95 差 {d['tail_ms']:+.2f} ms，首报 P95 差 {d['alarm_ms']:+.2f} ms。逐侧差异 {d['changed_views']}，裁剪数量差异 {d['crop_mismatches']}。")
    lines+=['', f"共 {summary['history_matches']}/{summary['history_checks']} 侧符合历史匿名结果，含初报、终判、回退和运动估计有效性。相对第一臂，含详细输出的摘要一致 {summary['formal_views_equal_to_A1']}/3456。未盲标，不能据此推断现场准确率。", '',
        '## 时限与裁剪', '',
        '保留历史双摄打时标，假定较晚时标后 45 ms 出队、20 ms 收齐，主机采用逐对实测耗时。按单队列推算，包含暖机。只对 576 对间的 575 次交接评分。沿用 20 ms 控制拍和 250 ms 图龄时限，序号 4481 的跨机时标关联未达严格标准。见[时限](时限.csv)与[历史时钟对照](预算.csv)。',
        '', '另对有裁剪的样本做乐观反算，保留两侧初报、二级检测和终判后处理耗时，将两分支都就绪后的剩余特征计算时间设为零。无裁剪样本保持原耗时。该反算只用于估计此阶段可争取的时间，未测取消裁剪后的识别与跟踪。见[按有无裁剪拆分](余量.csv)和[按数量汇总](裁剪.csv)。', '']
    for r in timing:
        z=next(c for c in costs if c['arm']==r['arm'] and c['cohort']=='all')
        lines.append(f"- {r['arm']} 在原相位超时 {575-r['window_ok']}/575，最佳相位超时 {r['minimum_bad']}/575。按乐观反算仍超 50 ms 的有 {576-z['optimistic_under50']}/576 对。")
    lines+=['', '## 计算图一致性', '',
        '初版预计算遗漏了切片共享的写入，整图探针发现偏差后停用该版。新实现保留可变目标的父张量，先运行零值、全一、正态及均匀随机探针，所有返回张量与 A 按零容差核对后才进入实拍。该检查仅针对锁定的两张图。',
        '', f"本次额外构建、探针和计时共 {meta['extra_setup_ns']/1e9:.2f} s。下列单图耗时为每轮连续 32 次的均值，未含图外步骤。", '']
    for k,name in [('main','主图'),('aux','裁剪图')]:
        p=meta[k]
        ms='、'.join(f"{p[v]:.2f}" for v in ('A1','B1','B2','A2'))
        lines.append(f"- {name}节点由 {p['before']} 变为 {p['after']}，A1、B1、B2、A2 各轮为 {ms} ms。")
    lines+=['','从工作树根运行 `bash unit_tests/task_p30w_s2r_rate/gpu/replay.sh verify` 重新核对摘要、派生统计和报告。用 `tests` 核对图及边界，需本机 CUDA。用 `gpu 新目录` 重新计时，耗时可能因系统负载而不同。此次未执行设备控制和在线推理。','']
    return '\n'.join(lines)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
