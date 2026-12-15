"""Check recorded timings, compare every view to frozen V10 and report wall-clock throughput."""
from pathlib import Path
from hashlib import sha256
import csv,json,sys
import numpy as np

from .overlap import timeline,ARMS
from .overlap_check import chain,concurrency

MOD=Path(__file__).parent
OLD=MOD.parents[2]/'unit_tests/task_p30w_s2r_rate/gpu'
PIN='3092a71cc0a70743a4c67559ae18d91265efbf3072da753793da960f3e7c2fd5'
MS=10**6


def require(ok,why):
    if not ok:raise ValueError(why)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def save(p,rows):
    with p.open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reference(meta):
    require(digest(OLD/'SHA256SUMS')==PIN,'old manifest')
    files={name:h for h,name in (row.split('  ',1) for row in (OLD/'SHA256SUMS').read_text().splitlines())}
    prev=OLD/'正式'
    for file in ['启动.json','逐对.csv','证据.json','计算图.json']:
        require(digest(prev/file)==files[str((prev/file).relative_to(MOD.parents[2]))],'old evidence')
    graph=load(prev/'计算图.json')
    params=load(prev/'启动.json')
    require(meta['prior']==graph['sources'] and all(
        digest(MOD.parent/'s2r_rate'/p)==h for p,h in meta['prior'].items()),'model')
    require(digest(MOD.parent/'s2r_reserve/fast_pair.py')==params['code']==meta['split'],'detector')
    require(meta['cpu']==params['cpu'] and meta['manifest']==params['manifest'],'settings')
    require(len(meta['units'])==2,'units')
    require(meta['implementation']=={f:digest(MOD/f) for f in ('overlap.py','overlap_run.py')},'code')
    for record in meta['units']:
        require(all(record[k]==params[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')),'model lock')
        for k in ('main','aux'):
            require(all(record[k][v]==graph[k][v] for v in ('fused','before','after')),'captured graph')
    rows=read(prev/'逐对.csv')[:584]
    require(all(r['arm']=='splitA1' and int(r['seq'])==j+4465 for j,r in enumerate(rows)),'reference')
    require(all(r[k+j+'_match']=='1' for r in rows[8:] for j in ('0','2') for k in
                ('full','first','fallback','ego_valid')),'history')
    return rows


def percentile(ns,p):
    return round(float(np.percentile(ns,p)/MS),6)


def score(arm,records,dues,truth):
    require(len(records)==len(dues)==len(truth)==584,'coverage')
    slots=1 if arm.startswith('serial') else 2
    prior={}
    current=[]
    touches=[]
    hot=records[8:]
    match=equal=changed=0
    for j,(raw,expected,target) in enumerate(zip(records,dues,truth,strict=True)):
        row={k:int(v) for k,v in raw.items() if k!='arm' and not k.startswith(('detail','terminal'))}
        require(raw['arm']==arm and row['seq']==4465+j and row['order']==j
            and row['warm']==int(j<8) and row['due_ns']==expected,'ordering')
        times=[row[k+'_ns'] for k in ('due','submit','begin','feature','post','finish')]
        require(all(row[k]==v for k,v in chain(*times).items()),'cost')
        slot=row['slot']
        require(slot in range(slots) and row['begin_ns']>=prior.get(slot,-10**12),'lane occupied')
        require(row['begin_ns']<row['decoded_ns']<=row['native_ns']<=row['feature_ns'],'aux')
        require(row['decoded_ns']<=row['primary_ns']<=row['lane_ns']<=row['initial0_ns']
            <=row['initial2_ns']<=row['feature_ns'],'primary')
        if j>0:
            require(last['submit_ns']<=row['submit_ns'] and last['finish_ns']<=row['post_ns']
                and last['initial2_ns']<=row['lane_ns'],'state order')
        prior[slot]=row['finish_ns']
        if j>=8:
            row['lag_ns']=row['submit_ns']-row['due_ns']
            row['blocked_ns']=row['lane_ns']-row['primary_ns']+row['post_ns']-row['feature_ns']
            row['gate_ns']=row['post_ns']-row['feature_ns']
            row['after_ns']=row['finish_ns']-row['post_ns']
            row['earliest_ns']=min((row['initial'+s+'_ns'] for s in ('0','2') if row['first'+s+'_alarm']),default=None)
            a=sum(raw['terminal'+s]==target['terminal'+s] for s in ('0','2'))
            b=sum(raw['detail'+s]==target['detail'+s] for s in ('0','2'))
            require(all(raw[k]==target[k] for k in ('first0_alarm','first2_alarm','full0_alarm','full2_alarm')) or a<2,'alarm digest')
            match+=a
            equal+=b
            changed+=int(raw['crops']!=target['crops'])
            if a!=2 or b!=2 or raw['crops']!=target['crops']:
                touches.append(dict(arm=arm,seq=row['seq'],matches=a,details=b,crops=row['crops']))
            current.append(row)
        last=row
    spans=[(r['begin_ns'],r['finish_ns']) for r in current]
    exposure=concurrency(spans)
    require(slots==2 or exposure==0,'spurious overlap')
    duration=current[-1]['finish_ns']-current[0]['due_ns']
    alerts=[r['earliest_ns']-r['due_ns'] for r in current if r['earliest_ns'] is not None]
    values=dict(arm=arm,n=len(hot),configured=slots,slots=len({r['slot'] for r in current}),
            on0=sum(r['slot']==0 for r in current),on1=sum(r['slot']==1 for r in current),match=match,details=equal,
            crops_changed=changed,first_alerts=len(alerts),first95=percentile(alerts,95),
            seconds=duration/1e9,pairs_s=round(len(hot)*1e9/duration,6),
            peak_inflight=1+int(exposure>0),overlap_ms=exposure/MS,
            share=round(exposure/duration,6),under50=sum(r['service_ns']<=50*MS for r in current),
            total_under50=sum(r['due_latency_ns']<=50*MS for r in current),
            overtakes=sum(r['feature_ns']<prev['feature_ns'] for prev,r in zip(current,current[1:])),
            started_early=sum(r['begin_ns']<prev['finish_ns'] for prev,r in zip(current,current[1:])),
            out_of_order=sum(r['seq']!=4473+j for j,r in enumerate(sorted(current,key=lambda r:r['finish_ns']))))
    for k in ['lag','wait','service','latency','due_latency','blocked','gate','after']:
        for p in (50,95,99,100):
            values[k+str(p)]=percentile([r[k+'_ns'] for r in current],p)
    return values,touches


def run(src,dest):
    meta=load(src/'启动.json')
    truth=reference(meta)
    times=timeline()
    require(meta['clock']==sha256(json.dumps(times).encode()).hexdigest(),'clock file')
    from_table=(src/'逐对.csv').is_file()
    if from_table:
        all_rows=read(src/'逐对.csv')
        require([r['arm'] for r in all_rows]==[k for k in ARMS for _ in range(584)],'source order')
    else:
        all_rows=[r for k in ARMS for r in read(src/(k+'.csv'))]
    stats=[]
    failures=[]
    for arm in ARMS:
        batch=[r for r in all_rows if r['arm']==arm]
        hz=arm.lstrip('abcdefghijklmnopqrstuvwxyz')
        row,bad=score(arm,batch,times[hz],truth)
        stats.append(row)
        failures+=bad
        print(arm,row['match'],row['details'],row['pairs_s'],row['due_latency95'],row['overlap_ms'])
    dest.mkdir()
    save(dest/'逐对.csv',all_rows)
    save(dest/'实测.csv',stats)
    with (dest/'启动.json').open('x') as fp:json.dump(meta,fp,indent=2)
    with (dest/'差异.json').open('x') as fp:json.dump(failures,fp,indent=2)
    with (dest/'报告.md').open('x') as fp:fp.write(report(stats,meta,failures))
    require(not failures,'decision discrepancy')


def report(stats,meta,failures):
    arms={r['arm']:r for r in stats}
    lines=['# P30W 双摄单卡交错复测','',
           '[逐对记录](逐对.csv) · [统计](实测.csv) · [运行环境](启动.json) · [结果差异](差异.json)','',
           '这批试验只在本机 RTX 4090 上重放旧 JPEG。保持 V10 权重、分辨率、裁剪、跟踪顺序和上一版融合图。每个工作单元独立持有检测模型、输入输出缓冲与两条 CUDA 流，两个单元共用同一张卡和 CPU 8–11。每对图像分配给先取到任务的空闲单元。双单元表示上限为二，如果前一对早已完成，第二个单元可能从未获派任务。通道状态更新和最终跟踪分别按双摄序号串行交接。','',
           '## 观测结果','',
           '所有耗时均为毫秒。排队从提交算到工作单元开始，服务从开始算到最终摘要可用。总时间从计划提交算起，含提交抖动、排队、两侧解码、输入摘要、特征推理、跟踪、运动估计、两条 CUDA 流同步和匿名摘要。只预读压缩 JPEG，不预解码。输出核对散列在完成后生成，仍占用该工作单元，影响下一次取任务。','',
           '|到达与调度|对/秒|排队 P95|服务 P50|服务 P95|总计 P50|总计 P95|总计最大|总计 ≤50|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def title(key):
        n=key.lstrip('abcdefghijklmnopqrstuvwxyz')
        return ('饱和' if n=='0' else n+' Hz')+(' 双单元' if key.startswith('overlap') else ' 单元串行')
    for n in ('15','10','0'):
        for prefix in ('serial','overlap'):
            a=arms[prefix+n]
            lines.append(f"|{title(a['arm'])}|{a['pairs_s']:.2f}|{a['wait95']:.2f}|{a['service50']:.2f}|{a['service95']:.2f}|{a['due_latency50']:.2f}|{a['due_latency95']:.2f}|{a['due_latency100']:.2f}|{a['total_under50']}/576|")
    lines+=['','双单元减去单元串行，负值表示耗时缩短。饱和组模拟整批同时到达，展示最大处理吞吐和一次性积压。固定频率组受输入频率限制。','']
    for n in ('15','10','0'):
        a,b=arms['serial'+n],arms['overlap'+n]
        lines.append(f"- {title(b['arm'])}两个槽位分别执行 {b['on0']} 和 {b['on1']} 对，有 {b['started_early']}/575 对在上一对输出前开始，累计服务区间重叠 {b['overlap_ms']:.2f} ms。排队 P95 差 {b['wait95']-a['wait95']:+.2f} ms，服务 P95 差 {b['service95']-a['service95']:+.2f} ms，总时间 P95 差 {b['due_latency95']-a['due_latency95']:+.2f} ms。")
    first=arms['overlap15']
    ratio=arms['overlap0']['pairs_s']/arms['serial0']['pairs_s']
    lines+=['',f"15 Hz 双单元的纯服务耗时在 50 ms 内有 {first['under50']}/576 对。饱和时双单元吞吐为原来的 {ratio:.2f} 倍。工作区间重叠只代表两个任务同时在途，含工作单元在进程内的等待。没有实测 GPU 内核的同时驻留比例。", '',
        '## 数据身份与时钟','',
        f"六轮都用 D4465–4472 预热、D4473–5048 评分，合计 3456 次处理，只有 576 对不同实拍。{sum(r['match'] for r in stats)}/6912 个逐侧匿名输出与上一版 A1 相同，详细结果摘要一致 {sum(r['details'] for r in stats)}/6912，裁剪数不同 {sum(r['crops_changed'] for r in stats)} 对。出现任一差异的样本共 {len(failures)} 对。特征先于前一对完成 {sum(r['overtakes'] for r in stats)} 次，终判乱序 {sum(r['out_of_order'] for r in stats)} 次。", '',
        '15、10 Hz 分别采用 s2r_rate.clock.observations(2, None)、(3, None) 前 576 对的收齐时刻差。该到达计划用 B 场前摄、假设的后摄和 D 场估计传输拼合。D 实拍仍用原来的图像与原单调时标计算运动，不代表相机已在 15 Hz 运行。预热间隔按目标频率等分，饱和组预热用 10 Hz。未测独立场、在线模型、设备处理速度或实机停车。', '',
        '逐对表以 D4473 的计划到达为零点，预热允许负数。所有 ns 量均为整数纳秒。due、submit、begin、decoded、primary、lane、initial0、initial2、native、feature、post、finish 依次描述计划到达、调用提交、工作开始、解码完成、主分支请求交接、主分支获准、两侧初报、独立二级检测完成、全部特征完成、进入最终跟踪与匿名结果可用。native 属于并行支路。order 是终判完成次序，从预热首对的 0 起计。', '',
        '吞吐按 576 除以最后一对完成相对正段计划起点的秒数。每种条件只跑一次，原次序为 '+ '、'.join(ARMS)+'。CPU 与 GPU 会受系统负载、时钟和温度波动影响。组间微小差异需要换序复测。', '',
        f"两套网络分别在计时前构建并经零容差探针核验，准备时间为 {meta['units'][0]['setup_ns']/1e9:.2f} s 和 {meta['units'][1]['setup_ns']/1e9:.2f} s。未使用时间外的图像预处理。", '',
        '在工作树根执行 `bash unit_tests/task_p30w_s2r_interleave/overlap/replay.sh verify` 可离线核对。用 `tests` 做单测，`gpu 新目录` 重新运行单卡实测。','']
    return '\n'.join(lines)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
