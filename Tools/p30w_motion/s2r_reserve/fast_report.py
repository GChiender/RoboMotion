"""Generate the interpretation from the two checked workbench runs."""
from pathlib import Path
import json, sys
from .fast_check import check_both


def report(root,out):
    check_both(root)
    first,second=[json.loads((p/'汇总.json').read_text()) for p in (root,root/'优先')]
    old=first['historic']
    body=[]
    add=body.append
    add('# P30W 双摄原图的 V10 推理时延')
    add('仅限 D 场 4473–5048 的 576 对 JPEG。两套调度各做一次 ABBA，均在同一工作站离线回放同一批图像。保留两视角、原始 RGB 尺寸、镜像、目标与车道识别、座椅裁剪复查、运动跟踪和全部原阈值。未连接实机，未更改模型或设备。')
    add(f"**这段记录无法靠缩短推理时间单独补齐。** 原记录中 {old['single']}/576 对在自己过期前完成，但只有 {old['bridged']}/575 次赶在上一对过期前完成，空窗合计 {old['gap_total_ms']/1000:.3f} s。即使后续服务耗时为零，也有 {old['budget_negative']} 次在下一对图像收齐前已失去上一对结果。此处只审查时效，不能认定画面净空。")
    add('## 各组实跑')
    add('表中时间为 ms。首报警按发生初报的 531 对取两侧首次阳性。初判不得据以放行。终判计入解码、跟踪、双路判定、CUDA 完成和生成匿名结果。')
    metrics=['|组与顺序|解码 P50|首报警 P50|终判 P50|P95|P99|最大|≤50 ms|≤30 ms|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    budgets=['|组与顺序|收齐后各自有效 /576|收齐后连续 /575|出队后连续 /575|收齐后空窗累计 s|假设 36 ms 到齐连续 /575|',
             '|---|---:|---:|---:|---:|---:|']
    differences=[]
    for prefix,r in [('并行',first),('优先',second)]:
        for key,arm in r['arms'].items():
            t=arm['times'];p=arm['profiles'];x=t['service_ns'];j=p['received']
            metrics.append(f"|{prefix} {key}|{t['decode_ns']['p50']:.2f}|{t['positive']['p50']:.2f}|{x['p50']:.2f}|{x['p95']:.2f}|{x['p99']:.2f}|{x['max']:.2f}|{t['below50']}|{t['below30']}|")
            budgets.append(f"|{prefix} {key}|{j['single']}|{j['bridged']}|{p['dequeued']['bridged']}|{j['gap_total_ms']/1000:.3f}|{p['sim36']['bridged']}|")
        for base,key in zip(('base','base2'),r['paired'],strict=True):
            a,b=r['arms'][key]['times'],r['arms'][base]['times']
            q=r['paired'][key]
            differences.append(f"- {key} 相对 {base} 同图终判节省中位 {q['delta']['p50']:+.2f} ms，{q['faster']}/576 对更快。首报警中位变化 {a['positive']['p50']-b['positive']['p50']:+.2f} ms，正值表示较晚。")
    add('\n'.join(metrics))
    add('\n'.join(differences))
    add('并行组 split 同时启动主图和独立的二级检测。它缩短了部分终判尾段，但 GPU 资源竞争使初报警推迟。优先组 splitPriority 先提交主图和输出拷贝，再允许另一 CUDA 流执行二级检测。两者都并行解码两侧 JPEG，仍按原顺序逐视图跟踪。两组各有独立基线，组内也有负载变化，不用最快一遍代表持续能力。')
    a=first['arms']['base']['times']
    add(f"以第一组首个基线为例，解码后到第二侧初判完成中位 {a['to_first2']['p50']:.2f} ms，至特征合并完成再用 {a['tail']['p50']:.2f} ms，策略与提交再用 {a['post']['p50']:.2f} ms。独立分段中位数不能直接相加。")
    add('按座椅裁剪数量分组的基线终判中位如下。'+'，'.join(f"{q['crops']} 个裁剪为 {q['p50']:.2f} ms（{q['n']} 对）" for q in a['by_crop'])+'。不同画面的内容也不同，不能把组间差异全部归因于裁剪。')
    add('## 图龄和交接')
    add(f"按较早图像的估计时间起算，双路出队中位 {old['dequeued']['p50']:.2f} ms，再到主机收齐的区间中位 {old['transport']['p50']:.2f} ms。图像到主机收齐累计中位 {old['arrived']['p50']:.2f} ms。原工作站回放从收齐到终判 P50/P95 为 {old['receipt']['p50']:.2f}/{old['receipt']['p95']:.2f} ms。原双摄帧间隔中位 {old['period']['p50']:.2f} ms，按原收齐计，上一对过期前的服务预算中位 {old['budget']['p50']:.2f} ms，最差 {old['budget']['min']:.2f} ms。")
    p=first['arms']['base']['profiles']['dequeued']
    add(f"理想 100 ms 出队加 100 ms 间隔后，250 ms 有效期剩 50 ms。若再为 20 ms 决策拍预留一整拍，则剩 30 ms。把传输压至零，仅按双路全部出队即开始服务，真实时标的预算中位 {p['budget']['p50']:.2f} ms，最小 {p['budget']['min']:.2f} ms。")
    add('\n'.join(budgets))
    add('每次预计完成时间等于两路都可用和上次完成两者的较晚者，再加本次服务耗时。连续要求该时刻不晚于前对较早图像的估计时标加 250 ms 再减两侧较大校时误差。原片段取冷队列，不丢帧。时序.npz 的 prev_slack 长度为 575，首项对应 4473 交接到 4474，负数表示空窗。sim36 仅假设 36 ms 收齐，再加本次完整服务时间，无 80% 折算，不能当成真机。')
    add(f"原终判共 {old['alarm']} 对报警，其中 {old['people']} 对有人相关风险。序号 {old['not_strict']} 未满足严格遥测关联，保留参与图像耗时统计，不能用于放行。报警一致只代表复现 V10，不证明识别正确或可通行。")
    add('## 复核边界')
    for name,r in [('并行',first),('优先',second)]:
        m=r['startup'];g=m['graphs']
        add(f"- {name}组使用 {m['gpu']} 和 PyTorch {m['torch']}，四个 CPU 核，单进程。原片与清单核验 {m['check_ns']/1e9:.2f} s，启动及 CUDA 图校验 {m['setup_ns']/1e9:.2f} s，8 对已解码预热共 {sum(m['warm_ns'])/1e6:.1f} ms。原有主图与裁剪图 CUDA 回放各 32 次，单次均值 {g[0]['optimized_ms']:.2f}/{g[1]['optimized_ms']:.2f} ms。")
    add('每遍重置跟踪器，再用 4465–4472 八对真实前史预热。启动.json 和逐对.csv 的 warm=1 单独保留。前史首对在重置后缺两侧自运动历史。正式每遍 1152 路次的初判、终判、回退、运动有效标志与原 D 完整匿名对象逐项一致，另将每侧内部跟踪和策略完整结果规范化散列，跨进程和调度核对。所有结果均来自这一个片段，重复运行未增加独立样本量。')
    add('逐对.csv 用单调时钟，所有 _ns 字段均以 ns 计。read_ns 单列磁盘读取。其余阶段以两份压缩 JPEG 在内存中、尚未开始解码为零点，含 JPEG 哈希校验。first0_ns 和 first2_ns 为完成初判的时刻偏移，feature_ns 包括二级检测和必要的裁剪复查。native_ns 只对调度组记录，基线 0 表示未单独计时。done_ns 与 service_ns 相同，到两侧跟踪完成并同步 CUDA、生成判定为止。独立比对、写盘、排队和等待双路到齐不计入服务时间。')
    add('当前应保留原告警语义。下一步需先改善相机出队和输送，再用独立实录检验。仅缩短分析链路或单独优化终判，均不足以证明连续有效。')
    add('复验入口为上级目录 replay.sh。check 可独立复算时序和回执，source 复核封存时钟与原判定，gpu 还需本地原片、冻结模型和空闲 GPU。')
    out.write_text('\n\n'.join(body)+'\n')


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
