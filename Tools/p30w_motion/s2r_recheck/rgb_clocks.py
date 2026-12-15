"""Strictly causal source audit. Never substitute a future sample for a missing observation."""
import bisect
from functools import lru_cache
import gzip
import json
import sys
from pathlib import Path
from collections import Counter
from s2r_rgb.inputs import MS, OLD, LIVE_RECORD, BASE, require, sha, jsonl, lines, write, describe

TOPICS={b'latentos/imu':'imu',b'latentos/joint_state':'state',b'latentos/joint_command_mit':'target'}
LIMITS={'imu':10*MS,'state':4*MS,'target':4*MS}
TIMELINE={'current':'d3f9bf0972ed83ff9067394b7ed49fb8d114bf337cbda57c724b493a2d02b034',
          'old':'c8dc2490039933f8c75a2fd9b8a95148a57faec46b74c4adc0000e8c09989779'}


def associate(board,host,t,arrival):
    return min(bisect.bisect_right(board,t),bisect.bisect_right(host,arrival))-1


def matched(a,b):
    return (a['boot']==b['boot'] and a['batch']==b['batch'] and
            {a['camera'],b['camera']}=={'video0','video2'})


def reasons(views,now,gap):
    out=[]
    if len(views)!=2 or not matched(*views):out.append('pair')
    if len(views)==2 and abs(views[0]['board_ns']-views[1]['board_ns'])>10*MS:out.append('sync')
    if not 0<=gap<=250*MS:out.append('gap')
    if any(not f['exact'] for f in views):out.append('content')
    if any(f['host_ns']>now for f in views):out.append('incomplete')
    if any(f['imu_age_ns'] is None or not 0<=f['imu_age_ns']<=10*MS for f in views):out.append('imu')
    if any(f['estimate_ns'] is None for f in views):out.append('clock')
    elif any(not 0<=now-f['estimate_ns']<=250*MS for f in views):out.append('age')
    return out


@lru_cache(20)
def metadata(path):
    return jsonl(path)


def telemetry(root,session,group,hashes):
    if group=='old':
        summary=root/'旧场时钟/summary.json'
        hashes[str(summary.relative_to(BASE))]=sha(summary)
        expected=json.loads(summary.read_bytes())['source_sha256']
        paths=sorted(BASE.parent/key for key in expected if '/raw/' in key)
        require(len(paths)==48 and all(path.parent==OLD/'raw' for path in paths),'raw mapping')
    else:
        paths=[session/f'raw/{j:06d}.jsonl.gz' for j in range(23,27)]
    events=session/'events.jsonl'
    starts=[q['host_mono_ns'] for q in jsonl(events) if q['event']=='transport_up']
    require(len(starts)==(2 if group=='old' else 1),'boot count')
    raw={(b,k):([],[],[],[]) for b in range(len(starts)) for k in LIMITS}
    for p in paths:
        digest=sha(p)
        if group=='old':require(digest==expected[str(p.relative_to(BASE.parent))],'raw digest')
        hashes[str(p.relative_to(BASE))]=digest
        chunk=int(p.name.split('.')[0])
        with gzip.open(p) as f:
            for line,b in enumerate(f,1):
                _,h,topic,x=b.split(b',',3)
                kind=TOPICS.get(topic[1:-1])
                if not kind:continue
                host=int(h)
                boot=bisect.bisect_right(starts,host)-1
                stamp=int.from_bytes(bytes.fromhex(x[35:51].decode()),'little')
                ts,hs,cs,ls=raw[boot,kind]
                require(not ts or (stamp>ts[-1] and host>=hs[-1]),'non-monotone stream')
                ts.append(stamp);hs.append(host);cs.append(chunk);ls.append(line)
    return raw


def verify(root,out,group):
    src=root/('时序_'+group)/'timeline.jsonl'
    require(sha(src)==TIMELINE[group],'timeline digest')
    rows=jsonl(src)
    session=OLD if group=='old' else LIVE_RECORD
    hashes={}
    raw=telemetry(root,session,group,hashes)
    records=[]
    boots={}
    diffs=[]
    for r in rows:
        for f in r['views'].values():
            path=session/'同步影像'/f['camera']/('%07d.jsonl'%f['segment'])
            key=str(path.relative_to(BASE))
            if key not in hashes:hashes[key]=sha(path)
            m=metadata(path)[f['idx']]
            boot=r['boot']
            require(boots.setdefault(boot,m['boot_id'])==m['boot_id'],'reboot')
            t,arr=f['board_ns'],f['host_ns']
            require(m['jpeg_markers'] and m['v4l2_flags']==73729 and m['sequence']==f['sequence']
                    and m['host_rx_mono_ns']==arr and m['board_unix_ns']==t==m['v4l2_mono_ns']+m['clock_offset_ns']
                    and m['board_dequeue_mono_ns']-m['v4l2_mono_ns']==f['dequeue_ns'],'camera metadata')
            refs={}
            for k,limit in LIMITS.items():
                stamps,hosts,chunks,line=raw[boot,k]
                i=associate(stamps,hosts,t,arr)
                if i<0 or t-stamps[i]>2000*MS or arr-hosts[i]>2000*MS:
                    refs[k]=dict(status='absent')
                    continue
                age=t-stamps[i]
                refs[k]=dict(status='ok' if age<=limit else 'expired',age_ns=age,stamp_ns=stamps[i],
                    host_ns=hosts[i],chunk=chunks[i],line=line[i],
                    previous_board_gap_ns=stamps[i]-stamps[i-1] if i else None,
                    previous_host_gap_ns=hosts[i]-hosts[i-1] if i else None)
            stamps,hosts,_,_=raw[boot,'imu']
            a=bisect.bisect_left(stamps,t-2000*MS)
            b=associate(stamps,hosts,t,arr)+1
            offsets=[hosts[j]-stamps[j] for j in range(a,b)]
            inferred=min(t+min(offsets),arr-f['dequeue_ns']) if offsets else None
            reference=(inferred==f['estimate_ns'] and
                       (not offsets or t-stamps[b-1]==f['imu_age_ns']))
            if not reference:diffs.append([r['batch'],f['camera'],inferred,f['estimate_ns']])
            records.append(dict(**f,boot=boot,batch=r['batch'],window=r['window'],refs=refs,
                origin_matches=reference,raw_estimate_ns=inferred,clock_uncertainty_ns=m['clock_uncertainty_ns'],
                history_n=len(offsets),history_spread_ns=max(offsets)-min(offsets) if offsets else None))
    require(len(set(boots.values()))==len(boots),'boot labels')
    path=out/(group+'_clocks.jsonl')
    lines(path,records)
    stats=dict(group=group,frames=len(records),boots=len(boots),sha256=sha(path),clock_disagreement=diffs,
               sources=hashes,code=sha(Path(__file__)),timeline=TIMELINE[group],
               uncertainty_ns=describe([r['clock_uncertainty_ns'] for r in records]),
               stream={k:Counter(f['refs'][k]['status'] for f in records) for k in LIMITS})
    write(out/(group+'_source.json'),stats)
    print(group,stats['stream'],'origin differences',len(diffs),diffs[:2],flush=True)


if __name__=='__main__':
    for tag in ('current','old'):verify(Path(sys.argv[1]),Path(sys.argv[2]),tag)
