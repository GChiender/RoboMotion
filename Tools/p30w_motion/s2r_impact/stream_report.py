"""Report the preserved clocks and the first observable V10 alarm transitions."""
from pathlib import Path
import json,csv,sys
import numpy as np
from s2r_recovery.budget_replay import onsets,save,MS,STEP,tick,load,require

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def quant(x):
    a=[int(v)/MS for v in x]
    return '%.2f–%.2f'%(min(a),max(a))

def med(x):return float(np.median([int(v) for v in x]))/MS

def audit(root,src):
    clocks=read(root/'交接.csv')
    group=[v for v in clocks if v['session']=='D' and 4474<=int(v['seq'])<=5048]
    gaps=[v for v in group if int(v['gap'])]
    require(len(group)==575 and len(gaps)==12 and all(v['last']=='video0' and int(v['first_slack_ns'])>0 for v in gaps),'explanation')
    table=read(root/'逐对.csv');summary=read(root/'汇总.csv')
    records=load('D')[0][4473:5049]
    events=[]
    arms={r['arm']:[v for v in table if v['arm']==r['arm']] for r in summary}
    require(all(len(v)==len(records) for v in arms.values()),'events')
    for name,key in [('alarm','first_ns'),('people_risk','people_ns')]:
        for i in onsets([r[name]for r in records]):
            base=records[0]['ready_ns']
            for arm,group_rows in arms.items():
                ref='pair2' if arm in ('one2','onePreview','oneBounded') else 'pair1'
                reference=int(arms[ref][i][key])
                new=int(group_rows[i][key])
                gains=[(tick(reference,base+j*MS)-tick(new,base+j*MS))//STEP for j in range(20)]
                events.append(dict(kind=name,seq=records[i]['seq'],arm=arm,ref=ref,ref_at_ns=reference,at_ns=new,
                    saved_ns=reference-new,positive=int(new<int(group_rows[i]['done_ns'])),
                    earlier=sum(x>0 for x in gains),later=sum(x<0 for x in gains),
                    min_steps=min(gains),max_steps=max(gains)))
    save(root/'边沿.csv',events)
    limits=[v for v in clocks if int(v['gap'])]
    msg=['# P30W 双摄迟到与单路预警','',
       '本轮仅在本机离线运行。D 场 4473–5048 主片段包含 576 对原始 MJPEG。四个方案均按主机单路实收时间以 1 倍速投递，再用固定 V10 识别。每次重置后先用前 8 对预热。逐路.csv、复判.csv 与限时复判.csv 使用主机收包时间轴。预警.csv 和限时预警.csv 记录回放机时钟，减去同序号的 shift_ns 可还原到主机时间轴。主片段共跑六遍，共用原片和历史场次。没有新的独立样本。','',
       '## 哪一段消耗了时间','',
       '沿用板端 V4L2 时标和既有主机对时，上一对有效截止为较早图像估计时刻加 250 ms，再扣两路较大时钟误差。交接.csv 与迟到.csv 用整数 ns 保留了每帧来源、时间和 SHA-256。按较晚侧实际收齐核算，C 场 6,399 次交接有 3 次已过期，D 场 5,300 次有 14 次。D 的首处 0→1 包含约 1.396 s 的采集间隔。其余 16 个超时在估算的双路出队时都还有余量。','',
       'D 主片段中，主机若能瞬时完成推理，仍有 12/575 次接不上上一对，均是前摄 video2 先到，后摄 video0 晚到。序号 4610、4613–4621、4641–4642。分段按上一对较早图像到下一对较早图像、后者到两路都出队、再到主机收齐计算。出队只是板端时间转到主机时轴的估计，无法把余下耗时全归给网线。','',
       '|条件|帧间隔 ms|至双路出队 ms|出队到收齐 ms|收齐后至上次截止 ms|','|---|---:|---:|---:|---:|']
    keys=['interval_ns','until_queue_ns','remaining_path_ns','slack_ns']
    for label,rows,reducer in [('全段中位',group,lambda x:'%.2f'%med(x)),('迟到中位',gaps,lambda x:'%.2f'%med(x)),('迟到范围',gaps,quant)]:
        msg.append('|'+label+'|'+'|'.join(reducer([v[k]for v in rows])for k in keys)+'|')
    require(len(limits)==17 and sum(int(v['queue_slack_ns'])<0 for v in limits)==1,'gaps')
    msg+=['',
       '这 12 次先到侧当时还剩 '+quant([v['first_slack_ns']for v in gaps])+' ms。仅按收齐后还留出完整 20 ms 回调计算，瞬时服务最多有 %d/575 次满足该余量。故单侧只能争取提前报警，不得单独放行。原遥测关联、双路 10 ms 对时上限和连续三次净空保持不变。'%sum(int(v['all_phases'])for v in group),'',
       '## 真实时间投递','',
       'A 使用原双路 V10。B 的主检测先按单侧原图加镜像运行，保留成对二级检测和复查。末尾补测 P 和 Q 仅对先解码侧另做正向预警，单侧图像填满既有固定张量形状，用单独的历史副本，再用原始双侧完整重算。任何单侧阴性均不能放行。P 不限制额外任务。Q 仅在上一对初报无阳性且先解码一侧距原收包不超过 8 ms 时启动预览。8 ms 只为限制新增负载，独立于 250 ms 许可时限。A 为 pair，B 为 one1 和 one2，P 为 onePreview，Q 为 oneBounded。P 和 Q 的预览用于已有非回退片段，遇到旧版回退时本试验直接停止。','',
       '下表单位为 ms，起点为原主机两路收齐。初报只统计至少一侧初报阳性的帧对。终判包括主机投递调度、解码、排队、跟踪、GPU 同步和生成匿名结果。匿名变化按每遍 1,152 路次计，内部变化比较完整浮点结果散列。过期按本对截止计算。','',
       '|遍次|初报对数|初报中位|初报 P95|终判中位|终判 P95|自身过期|匿名变化|内部变化|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in summary:
        msg.append('|%s|%s|%.2f|%.2f|%.2f|%.2f|%s|%s|%s|'%(v['arm'],v['tip'],*(float(v[k])for k in ['alert_ns_median_ms','alert_ns_p95_ms','full_ns_median_ms','full_ns_p95_ms']),v['expired'],v['changed'],v['internal']))
    msg+=['','## 告警刚出现时','',
        '按原 V10 终判正常转为报警的相邻帧定义边沿，首条阳性取本帧两侧初报中最早的报警，缺少初报则保留终判时刻。B1 对 A1，B2 对 A2，P 和 Q 对 A2。各起始相位按 20 ms 为一拍，遍历 0–19 ms。边沿.csv 中正值表示提早。B 的报警内容发生变化，只能对照时序。','',
        '|候选|边沿类型|事件数|提早中位 ms|全部相位提早|有相位更晚|','|---|---|---:|---:|---:|---:|']
    for arm in ['one1','one2','onePreview','oneBounded']:
        for kind in ['alarm','people_risk']:
            sub=[v for v in events if v['arm']==arm and v['kind']==kind]
            msg.append('|%s|%s|%d|%.2f|%d|%d|'%(arm,kind,len(sub),med([v['saved_ns']for v in sub]),sum(v['min_steps']>0 for v in sub),sum(v['min_steps']<0 for v in sub)))
    msg+=['','B 两次的匿名结果均有变化。后摄 4679 的初报增加人员风险标记，4858 缺失该标记。终判报警布尔值相同也不能证明人员识别一致。逐对.csv 保留各次差异，逐路内容不一致时额外标为不可采信。B 仅复用基线的双路终判类别进行时效审计，不能输出新许可。P 和 Q 在 ABBA 结束后单独补测，比较受同机负载影响，未随机化。','',
          'P 每对预览，单侧预警与原初报不一致 %s/576。Q 触发 %s 次预览，其中 %s 次初报内容不同。P 最晚终判落后收齐 %.2f ms，Q 最晚 %.2f ms。双路完整结果与原判定逐路核查。各遍使用原始收包与遥测故障，回调相位共 120 次，通行许可合计 %d，最长只连续 %d 对。首个故障为图像超龄或下一拍图像有效期不足，见门控.csv。不能由预警推断真实障碍类别、真实停车距离或净空。当前保留原调度，优先补测相机出队、传输和主机读取分段时间。'%(summary[-2]['preview_unmatched'],summary[-1]['preview_count'],summary[-1]['preview_unmatched'],float(summary[-2]['full_ns_max_ms']),float(summary[-1]['full_ns_max_ms']),sum(int(v['permits'])for v in summary),max(int(v['max_chain'])for v in summary)),'',
          '复查使用上级目录 replay.sh check。GPU 新测用 replay.sh gpu，需本机原片、既有权重和显存。时钟量测随负载变化，重复回放只验证流程和同源数据。']
    require(all(v['first_fault'] in ('image_deadline','age') for v in summary),'initial issue')
    with (root/'双路.md').open('x') as fp:print('\n'.join(msg),file=fp)
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
