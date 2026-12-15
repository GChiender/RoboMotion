"""Re-extract times and hashes with no dependency on clock, release or score modules."""
import bisect,csv,gzip,hashlib,json,sys,struct
from pathlib import Path
from collections import Counter
import numpy as np

MS=10**6
def readlines(p):
    with p.open() as f:return list(map(json.loads,f))
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def meta(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()


def source(out,lab):
    raw=lab/'P30W_运动采集/手动双向三圈_20261212T100859Z'
    records=readlines(out/'frames.jsonl')
    lock=meta(out/'timing.json')
    labels={'latentos/imu':'imu','latentos/joint_state':'state','latentos/joint_command_mit':'target'}
    limits={'imu':10,'state':4,'target':4}
    data={k:[] for k in limits}
    for key,s in lock['hashes'].items():
        file=raw/key
        assert sha(file)==s
        with gzip.open(file) as fp:
            for i,line in enumerate(fp,1):
                _,host,topic,payload=json.loads(line)
                if topic not in labels:continue
                t=struct.unpack('<q',bytes.fromhex(payload[34:50]))[0]
                data[labels[topic]].append((t,host,int(file.name.split('.')[0]),i))
    events=[]
    for k,s in data.items():
        for (u,h,_,_),(v,g,_,_) in zip(s,s[1:]):
            if g-h>20*MS:events.append((h+20*MS+1,k+'_rx'))
            if v-u>limits[k]*MS:events.append((g,k+'_board'))
        events.append((s[-1][1]+20*MS+1,k+'_terminal'))
        assert len(s)==lock['streams'][k]['count']
    assert [(int(r['at_ns']),r['kind']) for r in table(out/'faults.csv')]==[
         (t,k) for t,k in sorted(events) if t>=lock['first_ns']]
    print('verified packets and faults',sum(map(len,data.values())),len(table(out/'faults.csv')),flush=True)
    markers={}
    for key,digest in meta(out/'setup.json')['files'].items():
        p=raw/key
        assert sha(p)==digest
        if p.suffix=='.jsonl':markers[p.parent.name,int(p.stem)]=(p.with_suffix('.mjpg'),readlines(p))
    ts={k:[r[0] for r in d] for k,d in data.items()}
    assert len(records)==10602
    for n,r in enumerate(records):
        file,index=markers[r['camera'],r['segment']]
        q=index[r['idx']]
        assert r['seq']==n//2==q['sequence'] and r['camera']==('video0','video2')[n%2]
        assert r['host_ns']==q['host_rx_mono_ns'] and r['board_ns']==q['board_unix_ns']
        assert r['dequeue_ns']==q['board_dequeue_mono_ns']-q['v4l2_mono_ns']
        with file.open('rb') as fp:
            fp.seek(q['offset_bytes'])
            assert hashlib.sha256(fp.read(q['length_bytes'])).hexdigest()==r['sha256']
        a=r['board_ns'];b=r['host_ns'];x=r['refs']
        for k,s in data.items():
            j=bisect.bisect_right(ts[k],a)-1
            while j>=0 and s[j][1]>b:j-=1
            assert j>0 and tuple(x[k][name] for name in ('stamp_ns','host_ns','chunk','line'))==s[j]
            u=bisect.bisect_left(ts[k],a-2*10**9)
            assert r['anchors'][k]==a+min(h-t for t,h,_,_ in s[u:j+1])
        assert r['stamp_ns']==min(b-r['dequeue_ns'],*r['anchors'].values())
    print('verified images 10602, geometry of PTS and all 31806 latest references')


def full(out):
    raw=readlines(out/'gpu.jsonl');rows=readlines(out/'full.jsonl')
    refs=readlines(out/'frames.jsonl')
    assert len(rows)==len(raw)==5301
    assert rows[:1200]==readlines(out/'smoke.jsonl')
    previous=0
    intervals=[]
    for i,(r,v) in enumerate(zip(rows,raw)):
        assert r['seq']==r['batch']==i==v['seq'] and previous<v['infer']
        pair=refs[2*i:2*i+2]
        for j in range(2):
            assert pair[j]['sha256']==v['views'][j]['sha256']==r['views'][j]['sha256']
            assert pair[j]['host_ns']==v['due'][j]<=v['arr'][j]<=v['begin'][j]<v['end'][j]<=v['infer']
            assert v['infer']<=v['first'][j]<=v['complete'][j]<=v['done']==r['ready_ns']
        assert r['stamp_ns']==min(x['stamp_ns'] for x in pair)==v['done']-r['age_ns']
        assert r['alarm']==any(x['full']['alarm'] for x in v['views'])
        assert r['people_risk']==any(x['full']['near'] or x['full']['uncertain'] for x in v['views'])
        assert ('age' in r['invalid'])==(v['done']+max(x['uncertainty_ns'] for x in pair)-r['stamp_ns']>250*MS)
        assert r['gap_ns']==(v['done']-previous if i else 0)
        previous=v['done']
        if i:
            expiration=rows[i-1]['stamp_ns']+250*MS-rows[i-1]['conversion_ns']
            intervals.append([expiration-max(v['due']),expiration-min(v['first']),expiration-v['done']])
    assert intervals==[[int(r['budget_after_next_'+key+'_ns']) for key in ('rx','first','full')] for r in table(out/'handoffs.csv')]
    summary=meta(out/'report.json')
    assert all(sha(out/name)==s for name,s in summary['hashes'].items())
    for j,name in enumerate(['ideal_rx','first_side','full']):
        assert summary[name]['over']==sum(x[j]<0 for x in intervals)
    print('verified all 5301 original pairs, 5300 handoffs and alert identities')


def variant(out):
    d=meta(out/'D_alternate.json')
    for label in ('start','tail'):
        before=readlines(out/'gpu.jsonl')[:600] if label=='start' else readlines(out/'native_tail.jsonl')
        after=readlines(out/('small_'+label+'.jsonl'))
        assert len(before)==len(after)
        lost=0;persons=0
        for a,b in zip(before,after):
            assert a['seq']==b['seq'] and a['due']==b['due']
            for v,w in zip(a['views'],b['views']):
                assert v['sha256']==w['sha256']
                x=v['full'];y=w['full']
                lost+=int(x['alarm'] and not y['alarm'])
                persons+=int(bool(x['near']+x['uncertain']) and not (y['near']+y['uncertain']))
        assert d[label]['change']['lost_alarm']==lost and d[label]['change']['lost_people_risk']==persons
    print('verified 901 paired resolution controls')
    rows=readlines(out/'old_small.jsonl')
    stats=meta(out/'old_alternate.json')
    assert stats['sha256']==sha(out/'old_small.jsonl') and len(rows)==4222
    assert sum('test' in r for r in rows)==96 and sum(r['lost_alarm'] for r in rows)==stats['changed'].get('lost_alarm',0)
    for k in ('gold','test'):
        for z in ('hit','fp','occupied','linked_warning','gt'):
            assert sum(r[k][z] for r in rows if k in r)==stats['grades'][k].get(z,0)
    print('verified 4222 old predictions and 96 evaluation rows')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if sys.argv[2]=='source':source(folder,Path(sys.argv[3]))
    if sys.argv[2]=='full':full(folder)
    if sys.argv[2]=='variant':variant(folder)

    if sys.argv[2]=='variant':
        # Independently attribute the apparent local increase to individual frame identities.
        side=readlines(folder/'frames.jsonl')
        terminal=min(int(e['at_ns']) for e in table(folder/'faults.csv') if e['kind'].endswith('_terminal'))
        samples=[]
        for name in ('native_tail','small_tail'):
            raw=readlines(folder/(name+'.jsonl'))
            alarms=sorted([int(e['at_ns']) for e in table(folder/'faults.csv')]+[
                        r['first'][i] for r in raw for i,v in enumerate(r['views']) if v['first']['alarm']])
            ready=[r['done'] for r in raw]
            counter=Counter()
            for t in range(ready[0],ready[-1]+1,MS):
                n=bisect.bisect_right(ready,t)-1
                r=raw[n]
                q=r['seq']
                frame=side[2*q:2*q+2]
                if ready[n]<=t-20*MS or terminal<=ready[n] or any(v['full']['alarm'] for v in r['views']):continue
                if any(not f['strict'] or f['invalid'] for f in frame):continue
                if t+20*MS>min(f['stamp_ns'] for f in frame)+250*MS-max(f['uncertainty_ns'] for f in frame):continue
                if bisect.bisect_right(alarms,t)>bisect.bisect_right(alarms,t-20*MS):continue
                counter[q]+=1
            samples.append(counter)
        print('unique local increments by sequence',samples[1]-samples[0],'decrements',samples[0]-samples[1])
