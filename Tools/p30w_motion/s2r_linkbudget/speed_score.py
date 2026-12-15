"""Audit the recorded equal-precision scheduling benchmark and estimate ideal timing budgets."""
import json,csv,sys,shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_reserve import fast_measure as f
from s2r_reserve.fast_core import queue
from s2r_reserve.fast_check import fifo
from s2r_pairpath.window import original
from s2r_camloop.audit import overruns
from .speed_run import ARMS,FROZEN
from .speed_gate import decision

MS=1_000_000
require=f.require
def coverage(a,p,service,origin,scale_rows):
    t=p[:,1]
    rx=p[:,4]-origin
    require(np.all(p[:,3]<=rx),'transport')
    cases={'native':rx,'dequeue':p[:,3],'zeroDQ':p[:,2]+rx-p[:,3],
           'rx20':t+20*MS,'rx36':t+36*MS}
    limit=t+250*MS-p[:,5]
    rows=[]
    for k,inbox in cases.items():
        require(np.all(inbox>=p[:,2]) and np.all(np.diff(inbox)>0),'noncausal')
        ready=fifo(inbox,service)
        jobs=queue(inbox,t,p[:,5],service)
        require(np.array_equal(ready,[r[0] for r in jobs]),'fifo')
        z=p.copy()
        z[:,3]=inbox
        z[:,4]=ready
        misses=[int(np.sum(overruns(z,phase=i*MS)>250*MS)) for i in range(20)]
        room=limit[:-1]-ready[1:]
        rows.append(dict(arm=a,mode=k,queued=int(sum(ready>inbox+service)),
            self_ok=int(sum(ready<=limit)),continuous=int(sum(room>=0)),native_tick_ok=len(room)-misses[0],
            worst_tick_ok=len(room)-max(misses),best_tick_ok=len(room)-min(misses),all_ok_phases=misses.count(0),
            guaranteed=int(sum(room>=20*MS)),worst_continuous_ms=float(room.min()/MS)))
    budget=limit[:-1]-20*MS-fifo(t,service)[1:]
    # Scale the dequeue wait only. Preserve the observed transport remainder and camera phase.
    floor=p[:,2]+rx-p[:,3]
    for percent in range(101):
        inbox=floor+((p[:,3]-p[:,2])*percent+99)//100
        require(np.all(np.diff(inbox)>0),"inverted arrivals")
        finish=fifo(inbox,service)
        raw=limit[:-1]-finish[1:]
        tick=(finish[1:]+20*MS-1)//(20*MS)*(20*MS)
        scale_rows.append(dict(arm=a,retained=percent,strict_ok=int(np.sum(raw>=20*MS)),
            tick_ok=int(np.sum(limit[:-1]>=tick)),direct_ok=int(np.sum(raw>=0)),
            worst_margin_ms=float((raw.min()-20*MS)/MS)))
    return rows,float(budget.min()/MS)

def score(src,out,held=False):
    require(held==(src/"附加.json").is_file(),"treatment")
    if held:
        pins=json.loads((src/"附加.json").read_text())
        require(pins=={k:f.digest(Path(__file__).with_name(k)) for k in ["speed_hold.py","speed_barrier.py"]},"hold version")
    meta=json.loads((src/'运行.json').read_text())
    require(meta['reference']==FROZEN and len(meta['cpu'])==4,'wrong runtime')
    for n in ['speed.py','speed_run.py']:
        require(meta['implementation'][n]==f.digest(Path(__file__).with_name(n)),'code')
    with patch.object(f,'ARMS',ARMS):
        startup,locks,groups,gpu,full,frames=f.verify(src)
    require(meta==dict(startup,reference=FROZEN,implementation=meta['implementation']),'setup identity')
    with (src/'逐对.csv').open() as fd:
        order=[r['arm'] for r in csv.DictReader(fd)]
        require(order==[arm for arm in ARMS for k in range(584)],'arm ordering')
    clock=f.clocks(gpu,full,frames)
    p,old=original()
    selection=(p[:,0]>=4473)&(p[:,0]<5049)
    p,old=p[selection],old[selection]
    require(np.array_equal(p[:,0],f.at(clock,'seq')) and
            np.array_equal(p[:,4]-p[:,1],f.at(clock,'reference')-f.at(clock,'stamp')) and
            np.array_equal(p[:,5],f.at(clock,'uncertainty')),'alignment')
    scale_rows=[];result=[];per=[];pairs=[];costs={};breakdown=[]
    formal={arm:groups[arm][8:] for arm in ARMS}
    for arm in ARMS:
        lines=formal[arm]; row=f.stages(lines)
        d=f.at(lines,'service_ns')
        costs[arm]=d
        added,bound=coverage(arm,p,d,old,scale_rows)
        per.extend(added)
        summary=dict(arm=arm,n=len(lines),alarms=row['positive_n'],median=row['service_ns']['p50'],
             p95=row['service_ns']['p95'],p99=row['service_ns']['p99'],maximum=row['service_ns']['max'],
             initial=row['positive']['p50'],initial95=row['positive']['p95'],
             under50=row['below50'],under30=row['below30'],max_constant_rx=bound,
             direct_equal=sum(all(v[field+j+'_match'] for field in ['first','full','fallback','ego_valid'])
                              for v in lines for j in ('0','2')))
        result.append(summary)
        for entry in row['by_crop']:breakdown.append(dict(arm=arm,**entry))
    for left,right in [(0,1),(3,2)]:
        a=ARMS[left];b=ARMS[right]
        diff=costs[a]-costs[b]
        changes=sum(any(v[k+j]!=w[k+j] for k in ('detail','terminal'))
                    for v,w in zip(formal[a],formal[b],strict=True) for j in ('0','2'))
        counts=sum(v['crops']!=w['crops'] for v,w in zip(formal[a],formal[b],strict=True))
        pairs.append(dict(ref=a,trial=b,gain_ms=float(np.median(diff)/MS),
            tail_ms=result[right]['p95']-result[left]['p95'],
            alarm_ms=result[right]['initial95']-result[left]['initial95'],
            faster=int(np.sum(diff>0)),differences=changes+counts,changed_views=changes,crop_mismatches=counts))
    all_equal=sum(all(v[k+j]==formal[ARMS[0]][i][k+j] for k in ('detail','terminal'))
                for a in ARMS[1:] for i,v in enumerate(formal[a]) for j in ('0','2'))
    recommend=decision(pairs) and all_equal==3456 and all(r['direct_equal']==1152 for r in result)
    out.mkdir()
    for name,values in [('服务',result),('预算',per),('配对',pairs),('裁剪',breakdown),('出队',scale_rows)]:
        f.save(out/(name+'.csv'),values)
    if held:shutil.copyfile(src/"附加.json",out/"附加.json")
    for name in ['运行.json','启动.json','逐对.csv']:
        with (out/name).open('xb') as g,(src/name).open('rb') as srcfile:shutil.copyfileobj(srcfile,g)
    record=dict(held=held,locks=locks,reference_arms=ARMS,recommend=recommend,formal_views_equal_to_A1=all_equal,
                comparisons=3456,history_matches=sum(r['direct_equal'] for r in result),
                history_checks=4608,non_strict=[x['seq'] for x in clock if not x['strict']],
                source=f.digest(src/'逐对.csv'))
    with (out/'证据.json').open('x') as fd:json.dump(record,fd,indent=2)
    return record,result,pairs,per,breakdown,scale_rows

def run(base,out):
    out.mkdir()
    trials=[score(base/k,out/k,held=(k=='hold')) for k in ['run','hold']]
    history=[]
    for run_name in ['run','hold']:
        with (base/run_name/'逐对.csv').open() as fd:
            block=[r for r in csv.DictReader(fd) if r['warm']=='0']
        history.extend([block[i:i+576] for i in range(0,len(block),576)])
    require(len(history)==8,'incomplete groups')
    mixed=sum(all(v[k+j]==history[0][i][k+j] for k in ('detail','terminal'))
             for arm in history[1:] for i,v in enumerate(arm) for j in ('0','2'))
    bycrop=[]
    for d,arm in enumerate(['run','hold']):
        for n,(l,r) in enumerate([(0,1),(3,2)]):
            aa=history[4*d+l];bb=history[4*d+r]
            for group in ['all','0','1','2','3']:
                sample=[(int(x['service_ns'])-int(y['service_ns']))/MS for x,y in zip(aa,bb,strict=True)
                        if group=='all' or x['crops']==group]
                if sample:
                    bycrop.append(dict(trial=arm,pair=n+1,crops=group,n=len(sample),gain_ms=float(np.median(sample)),
                                       faster=sum(t>0 for t in sample)))
    f.save(out/'按裁剪配对.csv',bycrop)
    report(out,trials,mixed,bycrop)
    for i,rows in enumerate(trials):print('candidate',i,rows[0]['recommend'],rows[2],flush=True)

def report(out,trials,mixed,bycrop):
    names=['直接并行','等主图拷出']
    eligible=[names[i] for i,trial in enumerate(trials) if trial[0]['recommend']]
    lines=['# 同一批双摄图像的 V10 判定速度','',
       ('符合本轮复验条件的候选为'+'、'.join(eligible)+'。' if eligible else '**两种调度均未通过预先设定的复验条件。**')+
       ' 这次复核的是已有模型的运行时间和输出一致性。没有改权重、裁剪阈值、检测分支或时限。原来两条检测流已经使用 CUDA Graph。A 沿用早期 split 双流版本，主检测与二级检测并行，主线人员头解码完再做座椅复查。B 把座椅复查也放入二级工作线程。追加的第二组在主检测结果复制到主机后才允许裁剪网络开始，避免它与主图网络直接竞争。','',
       '每组使用独立 A1、B1、B2、A2。每臂先从 D 序号 4465 暖机 8 对，再处理 4473–5048 共 576 对。总计 4608 次正式处理，但只有 576 对不同的实拍。两侧原始 JPEG 从内存开始计时，终判含完整检测、跟踪、运动估计、CUDA 同步及匿名摘要生成。磁盘、核对历史及写表耗时不计。首报警只取有任一侧初报的样本中最早的一侧，不可用于确认净空。','',
       '每个相邻配对分别要求同图节省中位至少 3 ms，终判与首报警 P95 均不延迟，所有判定一致。第二组是在查看第一组首 350 对之后提出，未作独立留出。','',
       '## 终判与首报警','',
       '表中单位均为 ms，时延取本机真实运行。首报警列在每臂阳性对中统计。','',
       '|方式|次序|首报警对数|首报警 P50|首报警 P95|终判 P50|终判 P95|终判最大|≤ 50 ms|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,(_,res,*_) in zip(names,trials):
        for r in res:
            lines.append(f"|{label}|{r['arm'][-2:]}|{r['alarms']}|{r['initial']:.2f}|{r['initial95']:.2f}|{r['median']:.2f}|{r['p95']:.2f}|{r['maximum']:.2f}|{r['under50']}|")
    lines+=['','同图终判节省取 A 减 B。两个 P95 变化取 B 减 A，正数表示更晚。','',
        '|方式|相邻配对|B 更快对数|同图节省中位 ms|终判 P95 变化 ms|首报警 P95 变化 ms|两侧输出变动数|裁剪数变动对数|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for label,(_,_,pairs,*_) in zip(names,trials):
        for r in pairs:
            lines.append(f"|{label}|{r['ref'][-2:]} / {r['trial'][-2:]}|{r['faster']}/576|{r['gain_ms']:+.2f}|{r['tail_ms']:+.2f}|{r['alarm_ms']:+.2f}|{r['changed_views']}|{r['crop_mismatches']}|")
    lines+=['']
    for label,(record,*_) in zip(names,trials):
        lines.append(f"- {label}。三臂相对 A1 的正式样本中，完整策略输出及匿名判定同时一致 {record['formal_views_equal_to_A1']}/3456 侧。四臂相对历史原件，初判、终判、回退和自运动有效标志均一致 {record['history_matches']}/4608 侧。")
    lines+=['',f'八次测量逐项与首次 A1 比较，两侧独立判定的完整值和匿名结果同时一致 {mixed}/8064。以下按基线裁剪数量分层，列出配对终判节省中位数，正值为 B 先完成，单位 ms。一个样本的分层不能估计重复性。[逐组配对](按裁剪配对.csv)','',
        '|裁剪数|对数|直接并行 1|直接并行 2|等主图 1|等主图 2|','|---|---:|---:|---:|---:|---:|']
    for c in ['0','1','2','3']:
        subset=[x for x in bycrop if x['crops']==c]
        if len(subset)==4:
            lines.append(f"|{c}|{subset[0]['n']}|"+'|'.join(f"{x['gain_ms']:+.2f}" for x in subset)+'|')
    lines+=['','## 同一段历史到达时间的逐对预算','',
        '保持接收顺序和当时双摄收齐估计，逐对加入各臂实测服务时间，串行处理，第一对无先前排队。每对期限取较早图像估计时标加 250 ms 减校时不确定度。自己有效按自身期限统计。连续交接要求在上一对到期前完成，原拍还向上取整到 D 的 20 ms 控制拍。预留一整拍要求提前至少 20 ms，覆盖所有相位。575 个交接都计算。','',
        '|方式|次序|历史收齐自己有效 /576|历史收齐连续 /575|原拍连续 /575|出队即收齐连续 /575|固定收齐上限 ms|可保留排队比例|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for label,(_,res,_,per,_,scaled) in zip(names,trials):
        for r in res:
            timing={k['mode']:k for k in per if k['arm']==r['arm']}
            n=timing['native']
            percentage=max((x['retained'] for x in scaled if x['arm']==r['arm'] and x['strict_ok']==575),default=None)
            said='无' if percentage is None else f'{percentage}%'
            lines.append(f"|{label}|{r['arm'][-2:]}|{n['self_ok']}|{n['continuous']}|{n['native_tick_ok']}|{timing['dequeue']['continuous']}|{r['max_constant_rx']:.2f}|{said}|")
    lines+=['',
        '出队即收齐保留实测的较晚出队时间，假设此后传输瞬时完成。固定收齐上限按每对较早驱动时标至整对收齐恒定时延，计算仍可全段连续且预留一整拍的最大值。可保留排队比例只缩放较晚驱动时标至双方出队完成这一段，保留每对历史出队后传输估计，在 0% 至 100% 间每 1% 取样。无表示即使假设零排队，也没有足够裕量覆盖每个相位。两项都是时钟反事实。','',
        '固定时延不代表本设备能达到。D 序号 4481 的历史校时关联未满足严格条件，沿用既有时钟计算以便比较。绝对时钟不具备独立标定。','',
        '本机 RTX 4090，PyTorch 2.7.0+cu128，CPU 限制在 8–11。同期有其他 CPU 作业，GPU 和系统均非独占。基线耗时存在波动，不把顺序影响当成算法收益。两次记录只检验原片离线推理，不验证新数据、现场识别准确率、设备端时延或实机动作。','',
        '[第一组逐对](run/逐对.csv) · [第二组逐对](hold/逐对.csv) · [第一组预算](run/预算.csv) · [第二组预算](hold/预算.csv) · [第一组排队](run/出队.csv) · [第二组排队](hold/出队.csv)']
    with (out/'报告.md').open('x') as fd:fd.write('\n'.join(lines)+'\n')

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
