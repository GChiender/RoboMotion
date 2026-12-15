"""Human readable, only internal evidence links."""
def report(rows,groups,base,faults,slices,summary):
    ages=[q['age_ms'] for q in faults if q['mode']=='old20']
    out=['# 停下后，双摄能证明前路畅通吗？','',
         '**不能独立证明。** 这台 P30W 的 D 场具备可复查的静止画面，缺少独立路径占用标注、外部位置与视野覆盖实测。等待可以取得新帧，不能排除共同盲区。任务应保持等待或转人工核实。','',
         '## D 场 · 实录双摄与板端时标','',
         f'核过原始 JPEG {2*len(rows):,} 张。{len(rows)} 对里有 {sum(q["valid"] for q in rows)} 对时标合格，{sum(q["quiet"] for q in rows)} 对符合静止代理，其中 {sum(q["candidate"] for q in rows)} 对还同时满足时标、简单图质、预警和完整结果均静默。按源时序计算最长连续段，不代表控制周期之间有持续许可。','',
         '|回零前的输入|至下一段或场末 ms|静止对|其中报警或预警|静默候选对|最长候选 ms|',
         '|---|---:|---:|---:|---:|---:|']
    for q in groups:
        out.append(f'|{q["window"]} · {q["name"]}|{q["duration_ms"]:.0f}|{q["quiet_pairs"]}|{q["quiet_warning"]}|{q["candidate_pairs"]}|{q["candidate_ms"]:.1f}|')
    out+=['','最后四个长转回零里，仅最后一段有候选。最长的一段来自开场小幅输入后的长等待。静止代理要求过去 500 ms 至较晚相机源时间内命令为零、陀螺模长 ≤0.05 rad/s、四轮绝对速度 ≤0.10 rad/s。含左端前驱，IMU、轮速、命令最大采样间隔分别 10、4、50 ms，只纳入双图收齐前收到的数据。轮滑、漂移和绝对位置仍未知。','',
         '双摄配对复用历史严格关联、同序号、源偏差 ≤10 ms 与完整结果图龄加换算余量 ≤230 ms。相邻序号必须连续且源时间间隔 ≤150 ms。源时间并非曝光真值，推理时标为冻结离线回放。图质筛查只拒绝全局灰度均值 ≤25、中央四分之一宽灰度标准差 ≤2、同侧近 20 帧 JPEG 完全重复。D 场被拒 '+str(sum(not q['rgb_quality'] for q in rows))+' 对，不能排除小面积遮挡、失焦、重编码冻结或真实运动模糊。','',
         '## C 场 · 有标注的独立诊断','',
         '选用已有 96 张主标注，另有重启时段 30 张只评障碍。下表先列主标注，最右列只看重启段。每格为错误数 / 可判样本。相同画面反复施加故障，不增加独立样本数。','',
         '|条件|风险无报警|明确畅通报警|风险双侧均静默|加灰度筛查后仍双静默|漏人物框|主障碍漏 / 正|主障碍误 / 负|重启障碍漏 / 正|重启障碍误 / 负|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,g in summary.items():
        a,b=g['main'],g['restart']
        ratio=lambda x,k,d:f"{x[k]}/{x[d]}"
        cells=[ratio(a,k,d) for k,d in [('miss','risk'),('clear_alarm','clear'),('pair_miss','pairs'),
                ('pair_residual','pairs'),('miss_box','boxes')]]
        cells.extend(ratio(x,k,d) for x in (a,b) for k,d in [('fn_scene','positive_scene'),('fp_scene','negative_scene')])
        out.append('|'+m+'|'+'|'.join(cells)+'|')
    fail=[]
    for i in sorted({r["batch"] for r in faults}):
        pair=[r for r in faults if r["mode"]=="blur9" and r["group"]=="main" and r["batch"]==i]
        if len(pair)==2 and any(r["obstacle"] or r["occupied"] for r in pair) and not any(r["alarm"] or r["obstructed"] for r in pair):
            fail.append(f'批 {i} · '+"、".join(f"{r['camera']} 片段 {r['segment']} 帧 {r['idx']}" for r in pair))
    out+=['','**双侧静默反例**　9 像素水平模糊后，以下风险对通过亮度及中央灰度离散度检查，且两侧均未报警。没有用历史画面变化率作筛查。','']
    out.extend('- '+v for v in fail)
    out+=['','风险为原场景障碍或明确人员占道。主样本有 3 张占道不确定，保留障碍与人物框指标。按 IoU ≥0.5 一对一匹配，检测人物不等于正确判断占道。双静默检查同一批两侧主标均齐全且至少一侧风险，只看完整输出，不含预警。未获得两侧同时标明畅通的主批次，无法估双侧净空误报率。重启障碍阴性不能推出无人。','',
          'archive 为原连续推理。其余每批清空历史，clean 为无注入基线。cover25、cover50 是全高中央灰条遮挡四分之一、二分之一，blur9、blur33 是水平盒式模糊，dark 为亮度 10%%，black 为全黑。old20 保留当前时标而回填同启动同侧前 20 帧图像，实际相差 %.1f–%.1f ms。只按当前风险评测，灰度筛查未额外借用旧帧身份。对照中故障同时施加于两侧，真实故障分布未知。'%(min(ages),max(ages)),'',
          '### 分时段复核','',
          '|片段|条件|已知风险无报警|障碍误判为有|漏人物框|','|---|---|---:|---:|---:|']
    for q in sorted((r for r in slices if r['scope']=='block' and r['mode'] in ('archive','clean','blur9','blur33','old20')),key=lambda r:r['first']):
        out.append(f'|{q["first"]}–{q["last"]}|{q["mode"]}|{q["miss"]}/{q["risk"]}|{q["fp_scene"]}/{q["negative_scene"]}|{q["miss_box"]}/{q["boxes"]}|'.replace('|0/0|','|无样本|'))
    out+=['','分段按原片段号，末段混有重启样本，人物仅按主标计。C 场是有目的抽样，可能与模型开发重叠，不能作为 D 场独立验收或全天概率。要判净空，需要同场外部视角或量距证据覆盖拟行走的整条扫掠区，另做同步标注与跨场验证。','',
          '[逐对时标](逐对.csv) · [停后窗口](停后窗口.csv) · [标注图摘要](标注帧.csv) · [故障回放](故障.csv) · [分段](分段.csv) · [汇总](核验.json) · [冻结模型复测](识别/复测.json)','']
    return '\n'.join(out)
