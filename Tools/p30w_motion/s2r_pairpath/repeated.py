"""Read-only content diagnostic. No controller hooks or image export."""
import json
from pathlib import Path
import sys
import numpy as np
from s2r_newaisle.texture_run import digest,read,write,require
from .outage import SITES,CASES
from .outage_audit import HERE,wire
SRC='14ea7f845a715c1624c9bf403ee22ef89e007639700c78b05e3b5a865458e0b4'
TRIAL='546944dd270807d1e8651e05566d63c435f7a7615d493c55efaee333b9d4eaef'
D_FILE='c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616'


def selftest():
    def counts(seq,pairs):
        return runs(np.array(seq),np.array(pairs)).tolist()
    # Front alone unchanged, gap, fixed view including one legitimate pair of duplicates.
    require(counts([0,1,2],[[0,0],[0,1],[0,2]])==[[1,1,1],[2,1,1],[3,1,1]],'one camera')
    require(counts([0,1,3],[[0,0]]*3)[-1]==[1,1,1],'gap')
    require(counts([0,1,2],[[1,1]]*3)[-1]==[3,3,3],'static')
    # A one-byte change after repeated images must break pair equality.
    require(counts([7,8,9],[[0,0],[0,0],[1,0]])[-1]==[1,3,1],'change')
    try: counts([0,0],[[1,0],[1,0]])
    except ValueError: pass
    else: raise ValueError('stale counted')
    # A stationary healthy scene can be indistinguishable from freeze.
    # Only one onset per run. No further onset until the content changes.
    ids=np.arange(8)
    images=np.array([[0,0]]*4+[[1,1]]*4)
    trial=evaluate((runs(ids,images),ids*100,ids*100,0),'synthetic','edge10',None)
    pair,=[r for r in trial if r['view']=='pair' and r['observations']==3]
    require(pair['alarm_ticks_ms']=='200|600' and pair['outside']==2,'onset grouping')
    # A streak spanning the start of a challenge must not count as a new detection.
    ids=np.arange(24)
    cb=7600+ids*100
    images=np.array([[0,0]]*23+[[1,1]])
    trial=evaluate((runs(ids,images),cb+120,cb,0),'synthetic','freeze',9800)
    pair,=[r for r in trial if r['view']=='pair' and r['observations']==3]
    require(pair['hit_ms'] is None and pair['outside']==1,'preexisting repetition')


def runs(seq,pairs):
    """Current streak including donor, per-camera and simultaneous."""
    require(len(seq)==len(pairs)>0 and pairs.shape[1]==2 and (np.diff(seq)>0).all(),'order')
    eq=np.zeros((len(seq),3),bool)
    for i in range(1,len(seq)):
        if seq[i]!=seq[i-1]+1: continue
        eq[i,:2]=[np.array_equal(a,b) for a,b in zip(pairs[i],pairs[i-1])]
        eq[i,2]=eq[i,0] and eq[i,1]
    index=np.arange(len(seq))[:,None]
    return index-np.maximum.accumulate(np.where(eq,0,index),axis=0)+1


def sim(s,tag,row):
    folder=HERE/'试验'/tag/'4/ok'/s/'单穿'
    rgb,=folder.rglob(s+'-rgb.npz')
    bus,=folder.rglob('async.npz')
    require(digest(rgb)==row['rgb'] and digest(bus)==row['async_sha'],'input')
    with np.load(rgb) as z,np.load(bus) as a:
        px=z['rgb']
        clock=z['clock']
        updates=a['updates'][30:-1] # actual controller observations, omit terminal tick
        cap=a['capture'][6:]
    require(len(px)==2*len(cap) and np.array_equal(clock[::2,0],cap[:,1])
        and np.array_equal(clock[1::2,0],cap[:,1]) and (clock[::2,1]==0).all()
        and (clock[1::2,1]==1).all(),'pair roster')
    link=np.array(wire(tag)[:len(cap)],dtype=np.int64)
    require(np.array_equal(link[:,2],cap[:,3]),'link')
    # valid is a permission signal, not delivery. Filtering by it would drop
    # every human-positive frame and understate false positives at stops.
    require(np.array_equal(np.diff(updates[:,1])>0,updates[1:,4]==1),'arrival indicator')
    current=updates[(updates[:,4]==1)&(updates[:,1]>=6)&(updates[:,7]==0)]
    seq=current[:,1].astype(np.int64)
    t=current[:,0].astype(np.int64)
    index=np.searchsorted(link[:,0],seq)
    require((np.diff(t)>0).all() and np.array_equal(seq,link[index,0]) and (current[:,2]+20<=250).all()
        and (link[index,2]<=t*1000000).all(),'fresh')
    # Compare only newly delivered pairs, avoiding a large copy for normal streams.
    frames=px.reshape((len(cap),2,-1))
    visible=frames[:len(index)] if np.array_equal(index,np.arange(len(index))) else frames[index]
    return runs(seq,visible),t,cap[index,1].astype(np.int64),len(cap)-len(index)


def real():
    from s2r_recovery.simulate import CAM
    from s2r_camloop.timing import source
    src=CAM/'gpu.jsonl'
    require(digest(src)==D_FILE,'D archive')
    hashes=[]
    with src.open() as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            views={v['camera']:v['sha256'] for v in row['views']}
            require(row['seq']==i and set(views)=={'video2','video0'} and
                    all(len(bytes.fromhex(h))==32 for h in views.values()),'D index')
            hashes.append([views['video2'],views['video0']])
    raw=source()
    require(len(hashes)==len(raw)==5301,'D coverage')
    t=np.array([(max(d,e)-raw[0][0])/1e6 for _,_,d,e in raw])
    # Capture sequence only, no claims on delivery after inference.
    return runs(np.arange(len(raw)),np.array(hashes)),t,np.zeros(len(raw)),0


def evaluate(data,s,tag,stop):
    counts,t,cb,excluded=data
    inj=(cb>=7900)&(cb<9900)&(tag=='freeze')
    if tag=='freeze':
        require(inj.sum()==20 and np.all(counts[inj,2]>=2),'challenge')
    rows=[]
    for j,view in enumerate(('front','rear','pair')):
        for k in (2,3,4,6):
            alarm=counts[:,j]==k
            hit=np.flatnonzero(inj & alarm)
            first=np.flatnonzero(alarm)
            onset=t[inj][0].item() if inj.any() else None
            at=t[hit[0]].item() if len(hit) else None
            rows.append(dict(site=s,profile=tag,view=view,observations=k,pairs=len(t),
                 excluded=excluded,max_streak=int(counts[:,j].max()),same=int((counts[:,j]>1).sum()),
                 alarms=len(first),alarm_ticks_ms='|'.join(map(str,t[first])) if s!='D' else None,first_ms=t[first[0]].item() if len(first) else None,
                 outside=int((alarm&~inj).sum()),injected=int(inj.sum()),first_delivery_ms=onset,
                 hit_ms=at,delay_ms=at-onset if at is not None else None,
                 since_callback_ms=at-int(cb[inj][0]) if at is not None else None,
                 original_stop_ms=stop,lead_ms=stop-at if at is not None and stop is not None else None))
    return rows


def scan():
    a,b=HERE/'正式/来源.csv',HERE/'正式/闭环.csv'
    require(digest(a)==SRC and digest(b)==TRIAL,'frozen list')
    def index(p):
        return {(r['site'],r['profile']):r for r in read(p) if r['extended']=='0'}
    refs,labels=index(a),index(b)
    rows=evaluate(real(),'D','jpeg',None)
    for s in SITES:
        for tag in CASES:
            ref=refs[s,tag]
            stop=labels[s,tag]['first_stop_ms']
            rows.extend(evaluate(sim(s,tag,ref),s,tag,int(stop) if stop else None))
    return rows


def report(rows):
    def pick(view,k,tag):
        return [r for r in rows if r['view']==view and r['observations']==k and r['profile']==tag]
    def total(group,k):return sum(r[k] for r in group)
    def span(group,k):
        values=[r[k] for r in group if r[k] is not None]
        return [min(values),max(values)] if values else []
    detail=[]
    for v in ('front','rear','pair'):
        for k in (2,3,4,6):
            healthy=pick(v,k,'edge10')
            fault=pick(v,k,'freeze')
            labels=[r for tag in ('burst','both','front','rear') for r in pick(v,k,tag)]
            detail.append(dict(view=v,observations=k,healthy_pairs=total(healthy,'pairs'),
                healthy_alerts=total(healthy,'alarms'),healthy_sites=sum(r['alarms']>0 for r in healthy),
                detected_sites=sum(r['hit_ms'] is not None for r in fault),outside_fault=total(fault,'outside'),
                delay_ms=span(fault,'delay_ms'),lead_ms=span(fault,'lead_ms'),
                timing_pairs=total(labels,'pairs'),timing_alerts=total(labels,'alarms'),
                timing_excluded=total(labels,'excluded')))
    main=next(x for x in detail if x['view']=='pair' and x['observations']==3)
    faults=pick('pair',3,'freeze')
    rear=pick('rear',3,'edge10')
    originals=pick('pair',3,'jpeg')
    require(len(rows)==37*12 and len(faults)==6 and total(faults,'injected')==120,'coverage')
    return dict(read_only=True,control_modified=False,source_table_sha256=SRC,trial_table_sha256=TRIAL,
        D_index_sha256=D_FILE,D_encoded_pairs=originals[0]['pairs'],
        D_same_adjacent={v:pick(v,3,'jpeg')[0]['same'] for v in ('front','rear','pair')},
        main=main,candidate_tick_ms=span(faults,'hit_ms'),since_first_injected_callback_ms=span(faults,'since_callback_ms'),
        original_first_stop_ms=span(faults,'original_stop_ms'),
        rear_only_healthy_false_alarms={r['site']:r['alarms'] for r in rear if r['alarms']},
        sensitivity=detail)


def markdown(rows,data):
    main=data['main']
    table=['|地图|首个重复对投递|可报|原 STOP|提前量|',
           '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['view']=='pair' and r['observations']==3 and r['profile']=='freeze':
            table.append('|{site}|{first_delivery_ms}|{hit_ms}|{original_stop_ms}|{lead_ms}|'.format(**r))
    compare=['|观察路|连续帧对数|冻结命中图|健康误报次数|健康误报图|冻结窗外次数|积压及缺帧对照告警|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in data['sensitivity']:
        compare.append('|{view}|{observations}|{detected_sites}|{healthy_alerts}|{healthy_sites}|{outside_fault}|{timing_alerts}|'.format(**r))
    return f"""# 双摄画面重复只读对照

六张图各注入一次双路冻结，连续三对内容相同时检出 {main['detected_sites']}/6。健康档 {main['healthy_pairs']} 对出现 {main['healthy_alerts']} 次双路告警。
单独看后摄时，健康 V709 和 V730 各误报两次。V730 后摄在注入前已连续重复，到冻结窗内没有新增告警。这解释了计次表中后摄漏报一图的原因。

## 投递与停车时刻（毫秒）

{chr(10).join(table)}

每图按同一段 D 时钟、假设附加 10 ms 预算进行回放。20 对连续复制前一对的两路 RGB。
首个被复制画面回调至可报 {data['since_first_injected_callback_ms'][0]} ms，首个重复对投递至可报 {main['delay_ms'][0]} ms。
原 STOP 是相应冻结试次原控制器的首次停车事件。提前量仅作时序对比，没有把告警接入运动控制，没有实测新的制动距离或判断是否能安全恢复。计算耗时未加入投递时间。

## 阈值与对照

{chr(10).join(compare)}

- 每张图读取 outage 对应主试次，排除延展复本。只按新投递、序号连续且时间门有效的完整帧对累计，跳号重置。保留有障碍或尚未授权的画面。剔除预热、末尾无控制采样、重复读取以及时间故障锁定后投递。
- front 和 rear 各比较本路相邻帧的全部 RGB 字节。pair 要求两路同时各自相同。连续数含原始基帧，每段只在首次达阈值时计一次。命中要求首报落在受干预的投递段，窗外误报单列。告警.csv 的 profile 为干预种类，view 为比较路，alarm_ticks_ms 为仿真告警时刻。
- 六图各另有积压、共同缺帧、前路缺帧、后路遮去一帧四个时间对照。时间门故障前共计 {main['timing_pairs']} 对，另有 {main['timing_excluded']} 对已生成且没有进入本对照计数。此类故障缺乏图像时无法据内容判断，原时间保护始终保留。

## 实机证据及边界

D 场已有 JPEG 指纹按双路采集序号核对 0 至 5300，前后摄各 5300 个相邻比较，完全重复分别为 {data['D_same_adjacent']['front']} 和 {data['D_same_adjacent']['rear']} 次。只核对编码指纹，没有解码实拍、输出指纹或逐帧信息。此处未建立真实推理投递时延或冻结真值，不能据此估算实机检出率和健康误报率。
同样场景重编码、噪声、局部冻结或单侧冻结都可能漏报。双路稳定静景也可能产生完全相同的内容。全量六图复用同一时钟与注入窗口，不能推断跨设备或独立场次性能。本项只报告内容重复，未改变策略和保护条件。
"""


def main(path):
    selftest()
    rows=scan()
    data=report(rows)
    text=markdown(rows,data)
    path.mkdir(parents=True,exist_ok=False)
    write(path/'告警.csv',rows)
    (path/'汇总.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    (path/'报告.md').write_text(text)
    print('PASS',len(rows),data['main'])


if __name__=='__main__':main(Path(sys.argv[1]))
