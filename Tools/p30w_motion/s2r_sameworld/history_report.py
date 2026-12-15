"""Publish the sealed audit using only its recomputed tables; no additional model runs."""
from pathlib import Path
import json,sys
from .history_score import require,read

def val(x,digits=2):
    return '—' if x=='' else f'{float(x)/1e6:.{digits}f}'

def report(out):
    get=lambda name:read(out/(name+'.csv'))
    meta=json.loads((out/'复核.json').read_text())
    groups=get('同序汇总')
    warm=get('预热')
    stats=get('异序双路')
    times=get('时延')
    fields=get('字段')
    stages=get('首报分解')
    segments=get('重关联')
    truth=get('摘要')
    require(len(warm)==8 and not any(int(x['changed']) for x in warm+groups),'same-history mismatch')
    require(all(int(x['posthoc'])==0 and int(x['discordant'])==0 for x in truth) and
        set(x['field'] for x in fields)<={'decision.people[].track_id','decision.occupancy[].evidence.lane10.track_id','decision.detections[].track_id'},
        'residual changes require manual review')
    require([int(x['pairs']) for x in groups]==[13456,8074,5382],'coverage')
    require([int(x[k]) for x in stats[1:2] for k in ('changed0','changed2','neither')]==[1185,5003,241],
            'not the same historical counts')
    section=dict(all='整段',prefix='前段',suffix='尾段',second='第二个完整循环',partial='末段')
    rows=[]
    line=rows.append
    line('# 连续时钟复验 · 同序对照与同图异历史')
    line('')
    line('同序对照覆盖全部 13,456 对，首报标志、终判标志、对外交付摘要、内部摘要、裁剪数均相同。'
         '尾段 5,382 对已补齐相同历史的原调度测量。旧同图异历史的后摄 1,185 帧、前摄 5,003 帧差异都能由跟踪编号解释，'
         '原定两处编号变换后仍有 5,141 对不同。补充核实检测项编号后仅在对照副本上变换第三处，剩余差异为零。原摘要与原始计时保留，未改权重。')
    line('')
    line('## 时间和输出分别核对')
    line('')
    line('沿用连续时钟 01 的 900 秒时间窗、B/D 混合时标、D 录制双路图像。'
         '旧长测提前裁剪，本次在独立时段按原裁剪调度从头运行。'
         '两次均用本机 RTX 4090、两套工作单元、4 个物理核和同一双路到达时标。'
         '首报按有首报的图像对中最早报警的一侧计算，终判含全部图像对。'
         '计时起点均为相同的计划到达时刻。它们没有包含实机曝光到收包的全部时间。')
    line('')
    line('| 片段 | 对数 | 有首报的对数 | 首报 P95 原 → 提前 ms | 终判 P95 原 → 提前 ms | 终判最慢 原 → 提前 ms | 超龄对 原 → 提前 |')
    line('|---|---|---|---|---|---|---|')
    for r in groups:
        def arms(k,func=val):return ' → '.join(func(r[a+'_'+k]) for a in ('base','early'))
        line(f"| {section[r['segment']]} | {r['pairs']} | {r['base_first_count']} | {arms('first_p95')} | {arms('full_p95')} | {arms('full_max')} | {arms('late',str)} |")
    line('')
    g=groups[0]
    line(f"20 ms 消费周期，250 ms 超龄线。固定相位下最小余量为原调度 {val(g['base_min_slack'])} ms、"
         f"提前裁剪 {val(g['early_min_slack'])} ms。相位按 0 至 19 ms 逐毫秒试算，"
         f"至少一种相位超龄的对数依次为 {g['base_sensitive']}、{g['early_sensitive']}。"
         '逐对独立重建时标并用两种算法核查截止时刻，见 [相位](相位.csv) 与 [同序](同序.csv)。')
    line('')
    line('| 结果 | 同一输入更早的对数 | 更晚的对数 | 逐对差中位 ms | 两组 P95 之差 ms | 逐对差的 P95 ms |')
    line('|---|---|---|---|---|---|')
    for t in times:
        if t['segment']=='all':
            label=dict(alarm='首报',initial0='后摄首报',initial2='前摄首报',full='终判')[t['output']]
            line(f"| {label} | {t['early_faster']} | {t['early_slower']} | {val(t['median_delta'])} | {val(t['p95_delta'])} | {val(t['p95_delta_pairs'])} |")
    line('')
    line('上表差值统一用提前裁剪减原调度，负值表示提前。每路仅计该路有首报的对，样本数见 [时延](时延.csv)。')
    line('')
    line('| 有首报的样本 | 调度 | 对数 | 等待两侧 ms | 准备 ms | 等待推理 ms | 主处理 ms | 车道至首报 ms | 首报合计 ms | 首报到终判 ms |')
    line('|---|---|---|---|---|---|---|---|---|---|')
    for s in stages:
        if s['tape']=='long' and s['section']=='all':
            tag=dict(all='全部',none='无裁剪',crops='有裁剪')[s['scope']]
            a={'base':'原','early':'提前'}[s['arm']]
            values=' | '.join(f"{float(s[k+'_ms']):.3f}" for k in ('source','prep','wait','primary','lane','sum','rest'))
            line(f"| {tag} | {a} | {s['n']} | {values} |")
    line('')
    line('分段值均为主机可观察到的平均用时，前五段可相加，单段分位数不可直接相加。'
         '主处理包含同步与部分预处理，未直接测 GPU 内核。'
         '本次内部摘要取证在本对计时结束后进行，仍可能占用后续调度资源。'
         '两次测量的温度、竞争、采样时段不同，仅描述本次观测。'
         '另列历史短测的两核原调度与四核提前裁剪结果供追溯，见 [首报分解](首报分解.csv) 与 [资源背景](资源背景.csv)。')
    line('')
    line('## 为什么旧记录中的同一图像出现不同摘要')
    line('')
    line('D 场只有 5,301 对原图。先按 JPEG 4465 至 4472 预热 8 对，再按 4473 开始循环。'
         '逐一核实 10,602 个源 JPEG 的字节摘要。将新测保留的内部 JSON 按实际顺序重新散列，'
         f"覆盖预热和计分在内的 {meta['observed']:,} 个单路输出、{meta['unique_details']:,} 个不同摘要。"
         '只有同序原始摘要完全吻合后才进入跨历史对照。')
    line('')
    line('| 同图参照 | 对数 | 后摄变 | 前摄变 | 两路都变 | 都未变 | 原定判据剩余 | 事后扩展剩余 | 首轮推算编号增量 |')
    line('|---|---|---|---|---|---|---|---|---|')
    for r in stats:
        tag=('旧口径' if r['method']=='legacy' else '完整周期参照')+section[r['section']]
        line(f"| {tag} | {r['pairs']} | {r['changed0']} | {r['changed2']} | {r['both']} | {r['neither']} | {r['residual']} | {r['posthoc_residual']} | {r['predicted_shift'] or '逐帧核对'} |")
    line('')
    s=segments[1]
    line('后摄 video0 与前摄 video2 分开保留框历史，共用递增编号。源序号从 5300 回到 0 时，'
         '旧轨迹接续条件失效，两路重新关联，编号计数继续。'
         '仅输入原始相机元数据和框位置，调用冻结的同一跟踪算法重算每个分配和轨迹，'
         '同时运行各轮从零开始的对照。每帧核对编号、尾迹、交付状态及完整内部 JSON。'
         f"第一轮完整输入后摄新增 {s['new0']}、前摄新增 {s['new2']}，"
         '仅用这两个数的和，预测第二轮及末段的编号增量。')
    line('')
    line('旧口径使用计分开头 5,301 对，横跨一次图像回卷。完整周期参照只取从 0 到 5300 的首个整轮。'
         '两组用到部分相同图像，不可相加。编号只在对照副本上重命名。'
         '逐项保留字段名称、数值类型、顺序、轨迹和运动估计。')
    line('')
    line('预登记仅允许变更 people 与 occupancy 证据内编号。首次复核未通过，'
         '遗漏了 detections 对应编号。保留原判据，单列事后解释。'
         '所有含编号的检测项均逐个核对，其全部键值可由同序人员项投影复原，'
         '含框、轨迹和编号。仅向经核实的检测项编号应用相同映射，重算全部规范化 JSON 摘要。'
         '未改变轨迹、状态、位置、顺序。此项仍需在新独立场次验证。')
    line('')
    for x in fields:
        if x['section']=='suffix':
            line(f"- 尾段 {x['camera']} 的 `{x['field']}` 有 {x['count']} 处变化。")
    line('')
    line('同一帧可有多个人框和多个证据项。变化次数、变化帧数、变化对数分别见 [字段](字段.csv)、'
         '[摘要](摘要.csv)、[异序双路](异序双路.csv)。'
         '详细比对见 [偏移](偏移.csv)、[逐帧](逐帧.csv) 和 [重关联](重关联.csv)。')
    line('')
    line('## 范围与复验')
    line('')
    line('仅复验同一台工作站、同一录制来源及冻结模型的计算一致性。'
         '无独立新地点、人员身份真值、识别准确率、真实控制截止时间或实机安全结论。'
         '跟踪器的内部编号不是跨场地身份标识。原始录制内容不随软件包重复分发。')
    line('')
    line('从工作树根目录运行以下命令。verify 读取本次原调度实录和上层固定来源，离线重建全部正式表并逐字节比对。'
         '新一轮 GPU 测量的时延会变化，应使用新目录。')
    line('')
    line('''```bash
h="$PWD/unit_tests/task_p30w_s2r_sameworld/history"
"$h/replay.sh" verify
"$h/replay.sh" test regression
```''')
    with (out/'报告.md').open('x') as f:f.write('\n'.join(rows)+'\n')

if __name__=='__main__':report(Path(sys.argv[1]))
