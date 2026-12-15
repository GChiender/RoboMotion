"""Assemble the archived GPU runs and independently timed host and board faults."""
from pathlib import Path
import json
from s2r_rgb.inputs import sha,require,MS,jsonl
from s2r_recheck.rgb_clocks import telemetry,LIMITS
from .rgb_gate import telemetry_events,STEP,TTL

LOCK='be56962dda70a099712d81fc390d425c837f5ff38b5723f671367b08806f0662'
TAGS=('original1','fused1','fused2','original2')


def sources(lab,vision):
    source=vision/'时效分解01'
    manifest=source/'hashes.json'
    require(sha(manifest)==LOCK,'input archive changed')
    cert=json.loads(manifest.read_bytes())['vision']
    def load(p):
        require(sha(p)==cert[str(p.relative_to(vision))],'input modified')
        return jsonl(p) if p.suffix=='.jsonl' else json.loads(p.read_bytes())
    refs=load(vision/'交付复核01/current_clocks.jsonl')
    meta=load(vision/'交付复核01/current_source.json')
    session=lab/'P30W_运动采集/手动双向三圈_20261212T100859Z'
    hashes={}
    data=telemetry(None,session,'current',hashes)
    require(len(hashes)==4 and all(meta['sources'][k]==v for k,v in hashes.items()),'source mismatch')
    validation=load(source/'validity.jsonl')
    schedules={}
    for tag in TAGS:
        src=load(source/(tag+'.jsonl'))
        active=[r for r in validation if r['tag']==tag]
        require(len(src)==len(active)==576 and len(refs)==1152,'count')
        schedule=[]
        for k,(r,x) in enumerate(zip(src,active,strict=True)):
            q=x['full']
            shift=r['origin']-r['base']
            pair=refs[2*k:2*k+2]
            t=min(v['raw_estimate_ns'] for v in pair)
            d=max(v['clock_uncertainty_ns'] for v in pair)
            require(x['batch']==r['batch']==k and len(r['views'])==2 and
                r['done']+shift==q['ready_ns']==t+q['age_ns'] and d==q['conversion_ns'],'timestamp')
            alarms=[]; valid=True
            for i,(v,f) in enumerate(zip(r['views'],pair,strict=True)):
                require(v['camera']==f['camera']==('video0','video2')[i] and
                  v['sequence']==f['sequence']==4473+k and v['sha256']==f['sha256'] and
                  v['exact'] and f['host_ns']==r['due'][i]+shift and
                  r['due'][i]<=r['arr'][i]<=r['begin'][i]<=r['end'][i]<=r['infer']
                  <=r['first_times'][i]<=r['done'],'image identity or timing')
                a=v['first']
                if a['alarm']:alarms.append((r['first_times'][i]+shift,bool(a['near'] or a['uncertain']),v['camera']))
                for kind,limit in LIMITS.items():
                    m=f['refs'][kind]
                    valid&=(m['host_ns']<=f['host_ns'] and 0<=m['age_ns']<=limit
                        and 0<m['previous_host_gap_ns']<=STEP and 0<m['previous_board_gap_ns']<=limit)
            require(valid==x['strict_links'] and q['alarm']==any(v['full']['alarm'] for v in r['views'])
                and q['people_risk']==any(v['full']['near'] or v['full']['uncertain'] for v in r['views'])
                and bool(q['invalid'])==(q['age_ns']+d>TTL or q['gap_ns']>TTL),'decision')
            schedule.append(dict(batch=k,seq=k+4473,stamp_ns=t,strict_links=valid,skew_ns=x['skew_ns'],
                    received_ns=x['rx'],early=alarms,**q))
        schedules[tag]=schedule
    start=schedules[TAGS[0]][0]['stamp_ns']
    end=max(r[-1]['ready_ns'] for r in schedules.values())+STEP
    events=telemetry_events(data,LIMITS,start,end)
    return schedules,events,dict(vision_sha256=LOCK,raw_sha256=hashes,start_ns=start,end_ns=end,
                              transport_up_log_sha256=sha(session/'events.jsonl'))
