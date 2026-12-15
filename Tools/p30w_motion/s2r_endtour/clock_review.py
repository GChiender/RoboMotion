"""Standalone data-only audit. No imports from any policy, GPU runner, or simulation clock."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,json,shutil
import numpy as np
from .clock_core import (PACKAGE,HERE,OLD,HISTORY,NEW,MS,STEP,FRESH,WARM,PREVIOUS,CURRENT,HISTORICAL,
                         ORIGINAL,OLD_INPUT,CAPTURE,require,pin,read,save,sha,write,load)
from .clock_inputs import sources,MANIFEST,MODEL
from .clock_predict import predict
from .clock_signal import audit
from .clock_tail import tail

OLD_TICKS='a487f34852046884c7832a8d47ed8189b3cadccdc0bd28db6881e9acbfeb4696'
OLD_ENV='8ebedcd3ba45821e947ea611bdae0c9806370ea5907f80fa0fe661b2594e35e5'
HISTORY_ENV='8c00664b148b3e0e9410117a645982fa4d5c4198f74bc8714a809246202a342c'
NEW_ENV='c8fadb2e5803d1e9293055cac0963a0a37bbf8f2807e9f6272080268db13a0e9'
NEW_PLAN='9e406ce659d6a1fc1fb3153299976c72a614ac0b13462f18472daaeea8673d04'
LOCKED='58089d1ddbf0ae78549e98da9423a5d2e54826a058d90144abe20c7605b57188'
INITIAL=HISTORY/'原调度'
CHANNELS=['alarm','alarm_join_ns','latency_ns','after_join']
VALUES=[*CHANNELS,'alarm0_ns','alarm2_ns','slack_ns','age_ns','publish_wait_ns',
        'source_gap_ns','sides_ns','dequeue_ns','transfer_ns','source_age_ns','phase_loss_ns',
        'queue_ns','decode_ns','handoff','prior_gpu_ns','prior_post_ns','adjustment','lead','launch',
        'device','tail','primary','lane_tail','copy_wait','prep_wait','tick_wait_ns']
FIELDS=['changes','flags','diff_crop','source_terminal','source_bits','predicted_digests','predicted_bits','predicted_crop']

def structural(model):
    # Exclude speed measurements from the software and graph equality test.
    result={k:model[k] for k in ('gpu','torch','cv','sizes','transform_min','transform_max','frozen','clock')}
    result['graphs']=[{k:g[k] for k in ('before','after','folded','replaced')} for g in model['graphs']]
    for arm in ['main','aux']:
        result[arm]={k:model[arm][k] for k in ('before','after','fused')}
    return result

def metadata():
    base=load(pin(OLD/'环境.json',OLD_ENV))
    prior=load(pin(INITIAL/'环境.json',HISTORY_ENV))
    fresh=load(pin(NEW/'环境.json',NEW_ENV))
    require(prior['base']==HISTORICAL and base['input_sha']==prior['input_sha']==OLD_INPUT and
            fresh['input_sha']==CAPTURE and prior['parallel']==0,'series metadata')
    arch=structural(base['models'][0])
    for meta in (prior,base,fresh):
        require(len(meta['models'])==2 and all(structural(m)==arch and m['frozen']==MODEL for m in meta['models']),'graphs')
        require(meta['manifest']==MANIFEST and all(meta['physical'][str(k)]==base['physical'][str(k)]
            for k in [8,10,12,14]),'platform')
    require(fresh['code']==base['code'] and fresh['source']==base['source'] and fresh['plan']==base['plan']
        and fresh['base']==base['base'],'source references')
    pin(OLD.parent/'extended.md',base['plan'])
    pin(OLD.parent.parent/'SHA256SUMS',prior['prior'])
    for k,h in base['code'].items():pin(PACKAGE.parent/'s2r_continuum'/(k+'.py'),h)
    for k,h in prior['code'].items():
        pin(PACKAGE.parent/('s2r_continuum' if k in base['code'] else 's2r_sameworld')/(k+'.py'),h)
    plan=load(pin(NEW/'计划.json',NEW_PLAN))
    pin(NEW.parent/'plan.md',plan['plan'])
    pin(HISTORY.parent/'SHA256SUMS',plan['previous'])
    pin(PACKAGE/'source.py',plan['source'])
    require(plan['old_source']==fresh['code']['long_source'] and plan['end_ns']==1_200_000*MS and
            not plan['device'] and plan['pairs']==CURRENT and plan['inputs']==CAPTURE,'plan')
    return dict(graph=arch,original=HISTORY_ENV,base=OLD_ENV,current=NEW_ENV,plan=NEW_PLAN,code=fresh['code'],
                historical=HISTORICAL,original_source=ORIGINAL,baseline=base['base'],legacy_ticks=OLD_TICKS)

def predictions(folder):
    before=HERE/'预测'
    lock=load(pin(before/'锁定.json',LOCKED))
    pin(PACKAGE/'clock_core.py',lock['core'])
    pin(PACKAGE/'clock_predict.py',lock['code'])
    pin(before/'循环尾段.csv',lock['hash'])
    shutil.copyfile(before/'锁定.json',folder/'锁定.json')
    save(folder/'循环尾段.csv',predict())
    return read(pin(folder/'循环尾段.csv',lock['hash'])),lock

def match(ref,rows):
    require(len(ref)==len(rows)>0,'regression length')
    for i,(a,b) in enumerate(zip(ref,rows,strict=True)):
        for k,v in a.items():
            require(k in b and ('' if b[k] is None else str(b[k]))==v,f'legacy row {i}, key {k}')
    return True

def bands(values):
    names=['min','p50','p95','p99','max']
    if not values:return dict.fromkeys(names)
    return dict(zip(names,[round(float(x),2) for x in np.percentile(values,[0,50,95,99,100])]))

def paired(name,left,right):
    require(len(left)==len(right)>0 and all((a['seq'],a['measure_seq'])==(b['seq'],b['measure_seq'])
        for a,b in zip(left,right,strict=True)),'unpaired comparison')
    rows=[]
    for key in CHANNELS:
        pairs=[(a[key],b[key]) for a,b in zip(left,right,strict=True)]
        lost=sum(x is not None and y is None for x,y in pairs)
        gained=sum(x is None and y is not None for x,y in pairs)
        old=[x for x,y in pairs if x is not None and y is not None]
        new=[y for x,y in pairs if x is not None and y is not None]
        diff=[y-x for x,y in zip(old,new,strict=True)]
        a,b,d=bands(old),bands(new),bands(diff)
        rows.append(dict(comparison=name,channel=key,joint=len(diff),lost=lost,gained=gained,
            old_p50_ns=a['p50'],new_p50_ns=b['p50'],old_p95_ns=a['p95'],new_p95_ns=b['p95'],
            median_delta_ns=d['p50'],p95_delta_ns=d['p95'],faster=sum(x<0 for x in diff),slower=sum(x>0 for x in diff),
            same=diff.count(0)))
    return rows

def phases(name,rows):
    records=[]
    # Recheck every bit using actual next-tick waits, independently of the last admissible tick.
    for i in range(20):
        slacks=[]
        waits=[]
        for r in rows:
            wait=(i*MS-r['commit_ns'])%STEP
            use=r['commit_ns']+wait
            budget=FRESH+r['previous_ns']-use
            miss=budget<0
            require((r['phase_mask']>>i)&1==miss and (i!=0 or int(miss)==r['late']),'phase mismatch')
            waits.append(wait)
            slacks.append(wait+budget//STEP*STEP)
        records.append(dict(name=name,phase_ms=i,n=len(rows),late=sum(s<0 for s in slacks),
            min_slack_ns=min(slacks),max_wait_ns=max(waits)))
    return records

def total(rows,key):
    values=[t[key] for t in rows if t[key] is not None]
    return sum(values) if values else None

def summarize(name,rows):
    alarms=[t['alarm'] for t in rows if t['alarm'] is not None]
    finishes=[x['latency_ns'] for x in rows]
    late=[r for r in rows if r['late']]
    positives=[int(bool(r['full0_alarm'] or r['full2_alarm'])) for r in rows]
    both=sum(p and r['alarm'] is not None for p,r in zip(positives,rows))
    return dict(name=name,pairs=len(rows),first_seq=rows[0]['seq'],last_seq=rows[-1]['seq'],
        late=len(late),first_late_seq=late[0]['seq'] if late else None,slack_ns=min(t['slack_ns'] for t in rows),
        age_ns=max(t['age_ns'] for t in rows),phase_sensitive=sum(t['phases_late']>0 for t in rows),
        phase_late=total(rows,'phases_late'),reordered=sum(t['publish_wait_ns']>0 for t in rows),
        queue_gpu=sum(t['prior_gpu_ns']>0 for t in rows),crops=total(rows,'crops'),alerts=len(alarms),
        first_only=len(alarms)-both,full_only=sum(positives)-both,both=both,
        first_p95_ns=bands(alarms)['p95'],first_max_ns=max(alarms,default=None),
        finish_median_ns=bands(finishes)['p50'],finish_p95_ns=bands(finishes)['p95'],finish_max_ns=max(finishes),
        compared=sum(x['changes'] is not None for x in rows),predicted=sum(x['predicted_digests'] is not None for x in rows),
        **{k:total(rows,k) for k in FIELDS})

def tables(folder,series,comparisons):
    summaries=[]
    phases_all=[]
    quantiles=[]
    for name,rows in series.items():
        summaries.append(summarize(name,rows))
        phases_all.extend(phases(name,rows))
        for key in VALUES:
            ns=[x[key] for x in rows if x.get(key) is not None]
            if ns:quantiles.append(dict(name=name,metric=key,n=len(ns),**bands(ns)))
    save(folder/'汇总.csv',summaries)
    save(folder/'相位.csv',phases_all)
    save(folder/'分布.csv',quantiles)
    shifts=[r for n,a,b in comparisons for r in paired(n,a,b)]
    save(folder/'配对差.csv',shifts)
    # Per-pair onset and final timing, same JPEG identity and same scheduling order.
    rows=[]
    aligned=[series[k] for k in ('原调度','上一轮','本轮前段') if k in series]
    for group in zip(*aligned,strict=True):
        r=dict(seq=group[0]['seq'],measure_seq=group[0]['measure_seq'])
        for tag,t in zip(('original','prior','current'),group):
            for key in [*CHANNELS,'late','slack_ns','age_ns','tick_wait_ns','prior_gpu_ns','queue_ns']:
                r[tag+'_'+key]=t[key]
        rows.append(r)
    save(folder/'同序.csv',rows)
    return summaries,shifts

def history(frames,labels,meta):
    inherited=read(pin(OLD.parent/'实测/整场.csv',meta['baseline']))
    base=read(pin(OLD/'整场.csv',HISTORICAL))
    raw=read(pin(INITIAL/'整场.csv',ORIGINAL))
    require(len(base)==len(raw)==PREVIOUS+WARM and len(inherited)==8082,'history size')
    prior,preheat,_=audit(base,frames[:PREVIOUS],labels,1,inherited)
    released=read(pin(OLD.parent/'延长/逐对.csv',OLD_TICKS))
    match(released,prior)
    original,warm,_=audit(raw,frames[:PREVIOUS],labels,0,base)
    require(all(t[k]==0 for t in original+warm for k in FIELDS[:5]) and all(
        t[k]==0 for t in prior+preheat for k in FIELDS[3:5]),'historical equivalence')
    return original,prior,base,list(released[0])

def attribution(ticks,windows,variants):
    selected={}
    for label,condition,field in [('slack',lambda r:-r['slack_ns'],'finish_gain_ns'),
        ('first',lambda r:r['alarm'] if r['alarm'] is not None else -1,'first_gain_ns'),
        ('finish',lambda r:r['latency_ns'],'finish_gain_ns')]:
        focus=max(ticks,key=condition)
        seq=focus['seq']
        candidates=[x for x in variants if x['focus']==seq and x[field] is not None]
        cohort=[x for x in variants if label+'-' in x['tags'] and x[field] is not None]
        parts={}
        for x in cohort:
            if x[field]>0:parts[x['component']]=parts.get(x['component'],0)+x[field]
        lead=max(candidates,key=lambda x:x[field],default=None)
        events=[r for r in windows if r['focus']==seq]
        selected[label]=dict(seq=seq,slack_ns=focus['slack_ns'],latency_ns=focus['latency_ns'],alarm=focus['alarm'],
            prior_gpu_ns=focus['prior_gpu_ns'],prior_post_ns=focus['prior_post_ns'],
            source_age_ns=focus['source_age_ns'],phase_loss_ns=focus['phase_loss_ns'],after_join=focus['after_join'],
            publish_wait_ns=focus['publish_wait_ns'],
            prior_pair_ns=next((x['latency_ns'] for x in events if x['relative']==-1),None),
            max_gain=lead if lead and lead[field]>0 else None,positive_by_stage_ns=dict(sorted(parts.items(),key=lambda a:-a[1])))
    return selected

def report(folder,info,summary,paired_rows,hot,pilot):
    f=folder/'说明.md'
    r=summary[-1]
    def ms(x):return '无' if x is None else f'{x/MS:.3f}'
    lines=['# 双摄独立计时复核','',
       '本次检查基于单台工作站的离线 JPEG 回放，控制消费时刻按 20 ms 间隔推算。'
       '测量从排定输入或实际双侧收齐开始，止于首侧报警计算完成或整对策略处理完成。'
       '不含相机曝光到板端发送、消息发出与真实执行机构响应，也没有用巡检画面验证识别精度。','',
       f"共计 {r['pairs']} 对，另有 8 对预热。标准相位超期 {r['late']} 对，最小提交余量 {ms(r['slack_ns'])} ms。"
       f"平移控制相位后，有 {r['phase_sensitive']} 对在某个相位超期，合计 {r['phase_late']} 个对与相位组合。"
       f"共有 {r['alerts']} 对出现首报，首报 P95 为 {ms(r['first_p95_ns'])} ms，终判 P95 为 {ms(r['finish_p95_ns'])} ms。",'',
       '## 输入和证据范围','',
       '使用 B 的单侧间隔及相邻出队差，叠加 D 的双侧时差、收包与 UDP 下界。'
       '从 D 的传输序号 7 开始按 5294 对循环。D 的图像从原始序号 4465 开始按 5301 对循环，二者不锁相。'
       '共从本机存档逐张核验 10602 张原图。该输入时序属于合成负载，处理耗时来自连续实测。'
       '25 个模型和关联文件通过 SHA256 核对。程序及图结构的具体对照见复核.json。','',
       '前 13456 对按相同输入顺序核对早先调度、上一轮并行调度和本轮调度。'
       '本轮每侧逐条对照 D 的终端规范摘要和报警位。第一条预热将 ego_valid 按空历史处理。'
       '内部摘要、裁剪数和输出位的延长段预测在本轮整场 CSV 出现前冻结，只平移已验证字段中的跟踪编号。'
       '预测来自同一图像的前一循环，不能当作独立标签，也没有对延长段重新执行原调度。','',
       '## 前段同序配对','',
       '| 前段比较 | 通道 | 共同有效对 | 先前 P95 ms | 后测 P95 ms | 逐对差中位 ms |',
       '|---|---|---:|---:|---:|---:|']
    for pair in paired_rows:
        lines.append(f"| {pair['comparison']} | {pair['channel']} | {pair['joint']} | {ms(pair['old_p95_ns'])} | {ms(pair['new_p95_ns'])} | {ms(pair['median_delta_ns'])} |")
    lines+=['','其中 alarm 与 latency_ns 均从原排定输入计时，alarm_join_ns 与 after_join 从双侧最晚到达计时。'
       '首报只取有首报标志的侧，双侧首报取先完成的一侧。无首报留空。负差值表示后测更快，配对差与两个 P95 之差口径不同。'
       '首报和终判标志属于不同处理阶段，二者不同不直接计为检测错误。','',
       '## 局部尾延迟','',
       '按最短余量、最慢首报和最慢终判各取十对，保留前后两对。'
       '在主支路、辅助支路、线程槽、前序计算和顺序提交的约束下，用其余轮次相同 JPEG 和相同裁剪数的阶段中位值逐项置换。'
       '中位值不足整纳秒时向下取整，固定实际输入与线程槽分配。重算本对及随后两对。'
       '各项收益不可相加，负收益说明该段原本快于其他轮次。资源采样仅作邻近参考，无法证明负载是原因。','']
    for key,name in [('slack','最短余量'),('first','最慢首报'),('finish','最慢终判')]:
        event=hot[key]
        best=event['max_gain']
        text=f"- {name}出现在第 {event['seq']} 对，提交余量为 {ms(event['slack_ns'])} ms。双摄收齐时上一帧已过去 {ms(event['source_age_ns'])} ms，随后至终判 {ms(event['after_join'])} ms，其中等待前序特征 {ms(event['prior_gpu_ns'])} ms。取整时限减少可用时间 {ms(event['phase_loss_ns'])} ms。"
        if best:
            field='first_gain_ns' if key=='first' else 'finish_gain_ns'
            text+=f"单项变化最大的是 {best['component']}，在 {best['controls']} 个对照下，重新计算可缩短 {ms(best[field])} ms。"
        else:text+='没有可报告的正向单项变化。'
        lines.append(text)
    lines+=['','## 读表','',
       '逐对.csv 保存整数纳秒。previous_ns 为上一对前摄时刻扣除时钟不确定度。第一对按已有仿真约定取 −104002188 ns。'
       'commit_ns 取处理完成与上一提交加 20 ms 的较晚值。use_ns 向上对齐控制时刻。'
       '若 use_ns 超过 previous_ns 加 250 ms 则记录 late。slack_ns 是最迟可用时刻减提交时刻。'
       'source_age_ns 等于前摄间隔、双侧时差、最晚出队耗时、参考传输与最晚到达修正之和。'
       '逐对核验该值与 after_join、publish_wait_ns、phase_loss_ns、slack_ns 合计恰好 250 ms。'
       'phase_mask 从低位至高位分别表示 0 至 19 ms 的超期。','',
       '逐对.csv 中 changes、flags、diff_crop 分别是同序对照的四项摘要、四个报警位和裁剪数的差异个数。'
       '尾段这些列留空，预测差异另见 predicted_digests、predicted_bits、predicted_crop。'
       'source_terminal 和 source_bits 直接对照 D 侧输出。分布.csv 的数值均为纳秒。'
       '计时归因.csv 中 primary_copy 是从任务获准计算到主分支拷回的整个区间，包含主检测。'
       'regions 是辅助裁剪与同步，policy 是最终处理。尾窗.csv 记录相邻资源采样相对完成时刻的偏移。','']
    if not pilot:
        lines+=['## 语义差异','',
            f"在 {r['compared']} 对同序样本中，摘要、标志、裁剪数差异分别为 {r['changes']}、{r['flags']}、{r['diff_crop']}。"
            f"在另 {r['predicted']} 对延长样本中，预测差异分别为 {r['predicted_digests']}、{r['predicted_bits']}、{r['predicted_crop']}。"
            f"全场直接对照 D 的终端摘要和报警位分别有 {r['source_terminal']} 和 {r['source_bits']} 处差异。"
            f"预热另列，差异共 {info['warm_diff']} 处。",'']
    with f.open('x',encoding='utf8') as stream:stream.write('\n'.join(lines))

def publish(folder,pilot):
    meta=metadata()
    forecast,lock=predictions(folder)
    frames,labels,sources_info=sources()
    original,prior,base,fields=history(frames,labels,meta)
    source=OLD if pilot else NEW
    signatures={f:sha(source/f) for f in ('整场.csv','资源.csv','输入.csv','环境.json')}
    raw=base if pilot else read(source/'整场.csv')
    samples=read(source/'资源.csv')
    require(len(raw)==(PREVIOUS if pilot else CURRENT)+WARM,'full run')
    ticks,warm,times=audit(raw,frames[:len(raw)-WARM],labels,1,base,[] if pilot else forecast)
    save(folder/'逐对.csv',[{k:v[k] for k in fields+sorted(set(v)-set(fields))} for v in ticks])
    save(folder/'预热.csv',warm)
    series={'原调度':original,'上一轮':prior}
    comparisons=[('原调度至上一轮',original,prior)]
    if not pilot:
        common=ticks[:PREVIOUS]
        series.update(本轮前段=common,本轮新增=ticks[PREVIOUS:],本轮全程=ticks)
        comparisons.extend([('原调度至本轮',original,common),('上一轮至本轮',prior,common)])
    summary,shifts=tables(folder,series,comparisons)
    windows,variants=tail(raw,ticks,times,samples)
    save(folder/'尾窗.csv',windows)
    save(folder/'计时归因.csv',variants)
    hot=attribution(ticks,windows,variants)
    info=dict(pilot=pilot,metadata=meta,inputs=sources_info,lock=lock,raw=signatures,
        rows=len(ticks),columns=fields,legacy_cells=len(fields)*len(prior),warm_diff=sum(
        v[k] for v in warm for k in FIELDS[:5]),focus=hot,monitors=len(samples),windows=len(windows),
        control_tests=len(variants),missing_controls=sum(r['controls']==0 for r in variants))
    write(folder/'复核.json',info)
    report(folder,info,summary,shifts,hot,pilot)
    require(all(sha(source/f)==h for f,h in signatures.items()),'capture changed during audit')
    return summary[-1]

def hashes(path):
    return {k.name:sha(k) for k in sorted(path.iterdir())}

def run(mode):
    destination=HERE/'正式'
    if mode=='review':require(not destination.exists(),'already published')
    if mode=='verify':require(destination.is_dir() and not destination.is_symlink(),'not published')
    with TemporaryDirectory(dir=HERE) as d:
        generated=Path(d)/'checks'
        generated.mkdir(mode=0o700)
        summary=publish(generated,mode=='pilot')
        result=hashes(generated)
        if mode=='review':
            require(not destination.exists(),'concurrent audit')
            generated.rename(destination)
        elif mode=='verify':require(hashes(destination)==result,'published data mismatch')
        print(json.dumps(dict(mode=mode,files=result,summary=summary),ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('pilot','review','verify'))
    run(parser.parse_args().mode)
