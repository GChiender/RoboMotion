"""Separate replay consumer. Check release clocks, image identity, latching and unseen cases."""
import csv,sys,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np

def get(p):
    return json.loads(p.read_bytes())


def stream(p):
    return list(map(json.loads,p.open()))


def audit(folder,tag):
    measurements=stream(folder/(tag+'.jsonl'))
    frames=stream(folder/(tag+'_clocks.jsonl'))
    schedule=stream(folder/(tag+'_queue.jsonl'))
    counts=Counter()
    index=0
    most_recent={}
    for f in sorted(frames,key=lambda f:f['host_ns']):
        most_recent[f['camera']]=f
        if len(most_recent)<2:continue
        a,b=most_recent.values()
        if a['boot']!=b['boot']:continue
        if a['batch']!=b['batch']:
            counts['cross_attempts']+=1
            assert abs(a['board_ns']-b['board_ns'])>10**7
    oldboot=None
    for obs,trace in zip(measurements,schedule,strict=True):
        if trace['boot']!=oldboot:cpu=gpu=0
        oldboot=trace['boot']
        group=frames[index:index+len(obs['views'])]
        index+=len(group)
        for f,v in zip(group,obs['views'],strict=True):
            assert v['exact'] and all(f[k]==v[k] for k in ['camera','idx','segment','sha256','sequence'])
            for key,p in f['refs'].items():
                if p['status']=='ok':
                    assert p['host_ns']<=f['host_ns'] and 0<=f['board_ns']-p['stamp_ns']<= (10000000 if key=='imu' else 4000000)
        for i in sorted(range(len(group)),key=lambda j:group[j]['host_ns']):
            cpu=max(cpu,group[i]['host_ns'])
            assert cpu==trace['decode_start_ns'][i]
            cpu+=obs['decode_ns'][i]
        gpu=max(gpu,cpu)
        assert trace['first']['ready_ns']==gpu+obs['early_ns']
        gpu+=obs['full_ns']
        assert trace['full']['ready_ns']==gpu
        for route in ('full','first','single','serial'):
            x=trace[route]
            if not x['invalid']:
                assert 0<=x['gap_ns']<=250000000 and 0<=trace['sync_ns']<=10000000
                assert all(f['refs']['imu']['status']=='ok' for f in group)
                assert x['age_ns']==x['ready_ns']-min(f['raw_estimate_ns'] for f in group)
                assert x['age_ns']+x['conversion_ns']<=250000000
        counts['frames']+=len(group)
    assert counts['frames']==len(frames)
    return dict(counts)


def consume(folder):
    rows=stream(folder/'current_queue.jsonl')
    start=rows[0]['serial']['ready_ns']
    end=rows[-1]['rx_ns']
    trace=list(csv.DictReader((folder/'ticks.csv').open(encoding='utf-8-sig')))
    for q in trace:
        if q['session']!='current':continue
        good=prefix=count=i=0
        alive=True
        mode=q['mode']
        r=None
        for t in range(start+int(q['phase_ms'])*10**6,end,20*10**6):
            clean=True
            while i<len(rows) and rows[i][mode]['ready_ns']<=t:
                r=rows[i][mode]
                i+=1
                clean=clean and not r['invalid']
            clean=clean and not r['invalid'] and 0<=t-r['ready_ns']+r['age_ns']+r['conversion_ns']<=250000000
            alive=alive and clean
            good+=int(clean)
            prefix+=int(alive)
            count+=1
        assert (good,prefix,count)==tuple(int(q[k]) for k in ['fresh_ticks','prefix_ticks','ticks'])
    check=list(csv.DictReader((folder/'label_check.csv').open(encoding='utf-8-sig')))
    labels=[q for q in check if q['set']=='main' and q['camera']=='dual' and q['gt_occupied']=='True']
    assert len(labels)==13 and all(not q['full_issues'] for q in labels)
    return dict(Counter(q['link'] for q in labels))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('must run assertions')
    folder=Path(sys.argv[1])
    o={k:audit(folder,k) for k in ['current','old']}
    o['labels']=consume(folder)
    print(o)
