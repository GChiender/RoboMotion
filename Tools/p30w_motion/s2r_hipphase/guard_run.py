"""Reproducible synthetic secondary veto experiment, confined to local artifacts."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_impact.archive_local import b as inspector
from .frame_delay import ROOT,sha,require,dump
from .guard_audit import matrix

HOME=ROOT/'unit_tests/task_p30w_s2r_hipphase/guard'

def report(summary):
    labels=dict(normal='稳定且通畅',reported='封路当刻上报',boundary='提交当刻才上报',
        late='提交后 20 ms 上报',hidden='地图漏报',last='末次曝光当刻封路且漏报',
        blind='末次曝光后 1 ms 封路且漏报',joint_miss='地图和测距共同漏报',
        replay='旧帧被重用',other_job='观测来自其他工单',late_frame='末帧迟 1 ms',
        loss='中间帧缺失',occlusion='末帧遮挡',missing_block='封路漏报且中间帧缺失',
        low='高 40 mm 的障碍且漏报',narrow='射线间 5 mm 细杆且漏报',
        false_alarm='测距误报占用')
    table=['|工况|原流程误放|增加测距后误放|保留原通行|通畅时新增等待|',
           '|---|---:|---:|---:|---:|']
    table.extend('|{}|{}|{}|{}|{}|'.format(labels[r['case']],r['base_wrong'],r['wrong'],
        r['approved']-r['wrong'],r['excess']) for r in summary)
    return """# 首站提交前的独立测距复核

**建议将独立观测作为离线否决条件。** 在 34 个首站模拟工单中，正常通行全部保留。第 560 ms 路中出现宽 10 cm、高 1 m 的障碍，即使地图漏报或迟至 620 ms 才上报，新增测距在 600 ms 提交前也均要求等待。最后一帧之后的突入和两路共同漏报仍被全部误放。现有 P30W 实录没有这套外站硬件的数据，不能据此开放真机巡检。

## 实际重读与合成输入

复用本轮 34 个场地 normal 工单，每单只审第一站。在原始 sign.npz 重读 102 张图像，复核每帧哈希、识读结果、接收时间和版次。29 单图像延后 100 ms 到达，5 单延后 120 ms。首站窗口内每单核验 30 个零指令时隙和 31 个停稳采样。预审在第 400 ms 读第 350 ms 的客户端地图，申请上行 50 ms，权威服务第 600 ms 先处理已到报告，再按原版次和三帧判读提交。原有 ACCEPTED 事件只用于事后核对。未改变原有工单，也未从分歧点重新运行运动仿真。

独立测距是新增的理想化模拟输入。假设外站垂直阵列位于标高 3.6 m，覆盖整个平坦场地，每 25 mm 一根垂直射线，取首个可见箱体上沿或地面，再加均匀整数噪声 ±5 mm。只将量化后的毫米数组、工单标识、曝光与接收时刻传给复核器。复核器从原计划下一段折线与已有 0.8 m 半径生成检查区，不接收物体几何、故障名称或实际封路状态。障碍由各场原 detour 预案插入，另以几何距离核对确实侵入路线。原首站图像在 0、100、200 ms 拍摄，故障插入均在其后。

每单从第 540 ms 开始每 20 ms 曝光一次，共三帧，各 20 ms 到达。同一提交时刻先处理已到帧，不延后原提交。要求三帧均属于本次工单、顺序完整且按时。相对标定地面，所有区域内量测均在 ±10 mm 才算通畅。高差达到 80 mm 判占用，中间区间、缺值、遮挡或时标异常留待复查。原流程没有通行建议时测距不能单独放行。假设时钟、工单归属、标高和站点外参已经校准，未测外站计算和传输用时。

## 每种条件各 34 单

"""+"\n".join(table)+"""

除单独注明的条件外，封路发生在第 560 ms。上报恰在 600 ms 仍由原流程发现，620 ms 到达的内容不会提前使用。三项未能识别的情况如下。

1. **最后 20 ms 没有新观测。** 在每个工单逐毫秒枚举第 201 至 600 ms 的首次持续封路，均令地图漏报。原流程误放 13,600 个组合，加入测距后剩 680 个，全部集中在第 581 至 600 ms。该比例来自均匀枚举，不能当作实际事故率。
2. **新时标下可能仍是旧内容。** 共同漏报时给测距端注入与正常场地逐像素相同的地面回波，同时地图保持通行。三帧均有当期时标，系统无法区分两种情况。真正缺帧或画面无效时则等待。
3. **射线之间可能存在目标。** 将横截面 5 mm 见方的竖杆放在栅格交界处，其投影避开全部射线，测距图与空场完全一致。低矮目标覆盖足够多射线时可以进入不确定状态并等待。

每个条件仅改变首站审查窗口的观测，场地与原轨迹复用。未测运动途中制动、实物遮挡、背光、异步时钟、停稳后真实位移或新增硬件可达性。下一步需要独立标定的实际视场、观测完成时刻和传输尾延迟，再决定一份观测能覆盖到何时。

[工单来源](工单来源.csv) · [测距底图摘要](测距底图.csv) · [按项复核](条件复核.csv) · [分组](条件汇总.csv) · [逐毫秒封路](逐毫秒.csv) · [验证](验证.json)
"""

def build(folder):
    sites,frames,decisions,sweep,summary,counts=matrix()
    require(len(sites)==34 and sum(x['delay']==100 for x in sites)==29,'timing')
    require(len(sweep)==13600 and all(counts[t]==34*int(t>580) for t in range(201,601)),'blind')
    totals={r['case']:r for r in summary}
    for name,r in totals.items():
        require(r['n']==34 and r['wrong']==34*int(name in ('blind','joint_miss','narrow')),'fault')
        require(r['approved']==34*int(name in ('normal','blind','joint_miss','narrow')),'decision')
        require(r['base_go']==34*int(name not in ('reported','boundary')),'opening')
    indexes={(x['site'],x['image']):x['sha256'] for x in frames}
    for x in sites:
        for i in range(3):
            a,b,c=(indexes[x['site'],key+str(i)] for key in ('free','narrow','block'))
            require(a==b and a!=c,'indistinguishable')
    require(all(r['primary']=='go' and r['wrong']==int(r['ms']>580) for r in sweep),'deadline')
    meta=dict(offline=True,hardware=False,sites=len(sites),simulated_range=True,
              reread_signs=3*len(sites),conditions=len(summary),jobs=len(decisions),sweep=len(sweep),
              wrong_sweep=sum(counts.values()),first_blind_ms=581,commit_ms=600)
    folder.mkdir()
    for name,rows in [('工单来源',sites),('测距底图',frames),('条件复核',decisions),('条件汇总',summary),('逐毫秒',sweep)]:
        dump(folder/(name+'.csv'),rows)
    (folder/'验证.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    (folder/'报告.md').write_text(report(summary))
    for path in folder.iterdir():inspector.inspect_sim(path)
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
