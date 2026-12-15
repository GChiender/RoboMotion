"""V10 measured clocks on two archives. The tap may veto only; no actuator interface."""
from collections import Counter,defaultdict
from pathlib import Path
import sys, json, math, struct, gzip, csv, bisect
import numpy as np
from s2r_rgb.inputs import MS,OLD,BASE,LIVE_RECORD,jsonl,sha,write,lines,require,describe
from s2r_rgb.budget import longest
from .rgb_delivery import timing,identity
from .rgb_clocks import reasons, TIMELINE


def audit_imu(packets):
    count=0
    longest=0
    prev=None
    last=None
    onset=None
    for wire in packets:
        q=struct.unpack('<4sBBHQbqbq3dbq3dbq4d',wire)
        t=q[6]
        require(q[:6]==(b'LOCD',1,0,0,0xa7fd2381b9a3715,1) and t>0 and
                all(q[k:k+2]==(1,t) for k in (7,12,17)),'IMU header')
        signature=q[9:12]+q[14:17]
        norm=math.sqrt(sum(x*x for x in q[19:]))
        require(all(map(math.isfinite,signature)) and abs(norm-1)<.02,'IMU contents')
        if prev is None or not 0<t-prev<=10*MS or last!=signature:onset=t
        longest=max(longest,t-onset)
        prev,last=t,signature
        count+=1
    require(count>0 and longest<100*MS,'frozen or absent IMU')
    return dict(n=count,max_repeat_ns=longest)


def min_skew(frames):
    by_boot=defaultdict(list)
    for f in frames:by_boot[f['boot']].append(f)
    best=None
    for ff in by_boot.values():
        right=sorted((r['board_ns'],r['batch']) for r in ff if r['camera']=='video2')
        for v in ff:
            if v['camera']!='video0':continue
            k=bisect.bisect_left(right,(v['board_ns'],))
            for t,b in right[max(k-2,0):k+2]:
                if b!=v['batch']:
                    diff=abs(t-v['board_ns'])
                    if best is None or diff<best:best=diff
    return best


def use(age,valid,uncertainty):
    return valid and 0<=age and age+uncertainty<=250*MS


def csv_write(path,items):
    with path.open('x',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def originals(folder,tag,clocks):
    rawpaths=sorted(BASE/key for key in clocks['sources'] if '/raw/' in key)
    def packets():
        for path in rawpaths:
            require(sha(path)==clocks['sources'][str(path.relative_to(BASE))],'telemetry SHA')
            with gzip.open(path) as f:
                for b in f:
                    if b'"latentos/imu"' in b[:120]:
                        yield bytes.fromhex(json.loads(b)[3])
    stats=audit_imu(packets())
    stats['chunks']=len(rawpaths)
    if tag=='old':
        check=OLD/'同步影像/时间对齐/实时核对.json'
        capture=OLD/'capture.json'
        original=json.loads(check.read_bytes())
        stats.update(indexed_chunks=original['imu_closed_shards'],
            closed_chunks=json.loads(capture.read_bytes())['closed_segments'],
            pending=[original['cameras'][k]['counts']['pending'] for k in ('video0','video2')],
            check_sha=sha(check),capture_sha=sha(capture))
        require(stats['closed_chunks']==664 and stats['indexed_chunks']==663 and stats['pending']==[157,157],
                'archive changed')
    return stats


def summary(rows,mode):
    m=[r[mode] for r in rows]
    valid=[k for k in m if not k['invalid']]
    return dict(batches=len(m),valid=len(valid),invalid=len(m)-len(valid),
        causes=Counter(e for item in m for e in item['invalid']),
        age_ms=describe([item['age_ns']/MS for item in m if item['age_ns'] is not None]),
        ready_alarm=sum(v['alarm'] for v in valid),three_streams=sum(v['triple'] for v in valid),
        strict_three=sum(v['strict'] for v in valid))


def compile_rows(root,folder,tag):
    manifest=json.loads((folder/'profile.json').read_bytes())['streams'][tag]
    clocks=json.loads((folder/(tag+'_source.json')).read_bytes())
    source=root/('时序_'+tag)/'timeline.jsonl'
    profile=folder/(tag+'.jsonl')
    rawframes=folder/(tag+'_clocks.jsonl')
    require(sha(profile)==manifest['sha256'] and sha(rawframes)==clocks['sha256'] and
            sha(source)==TIMELINE[tag],'inputs')
    frames=jsonl(rawframes)
    min_cross=min_skew(frames)
    require(min_cross>10*MS,'possible alternate pairs')
    by_id={(r['batch'],r['camera']):r for r in frames}
    require(len(by_id)==len(frames),'frame identity')
    old_boot=None
    rows=[]
    tagpath={'first':'first','full':'full','serial':'full','legacy':'full'}
    for timed,saved in zip(jsonl(profile),jsonl(source),strict=True):
        num=saved['batch']
        if old_boot!=saved['boot']:
            cpu=gpu=serial=0
            old_boot=saved['boot']
        require(timed['batch']==num,'batch identity')
        views=[]
        for f in timed['views']:
            orig=by_id.pop((num,f['camera']))
            require(identity(orig,f) and identity(orig,saved['views'][f['camera']]),'content')
            v=dict(orig,exact=f['exact'])
            if not orig['origin_matches']:
                require(tag=='old' and v['refs']['imu'].get('chunk')==664 and num>=1955,
                        'unexplained clock')
            views.append(v)
        rx=[f['host_ns'] for f in views]
        require(rx==timed['rx'] and max(rx)==saved['rx_ns'],'capture mismatch')
        pre,begin,early,gpu=timing(rx,timed['decode_ns'],cpu,gpu,timed['early_ns'],timed['full_ns'])
        cpu=max(a+b for a,b in zip(pre,timed['decode_ns']))
        serial=max(serial,max(rx))+sum(timed['decode_ns'])+timed['full_ns']
        require(min(early,gpu,serial)>=max(rx),'pre-receive')
        new=dict(batch=num,boot=old_boot,window=saved['window'],rx_ns=max(rx),sync_ns=saved['sync_ns'],
                 decode_start_ns=pre,infer_start_ns=begin,original=saved['verdict'],
                 raw_changed=any(not v['origin_matches'] for v in views))
        dual=[dict(v,estimate_ns=v['raw_estimate_ns'],imu_age_ns=v['refs']['imu'].get('age_ns'))
              for v in views]
        for mode,t in [('legacy',gpu),('serial',serial),('first',early),('full',gpu)]:
            use_views=views if mode=='legacy' else dual
            gap=t-rows[-1][mode]['ready_ns'] if rows and rows[-1]['window']==new['window'] else 0
            errors=reasons(use_views,t,gap)
            # Clock bracket for board monotonic-to-wall conversion only, not one-way delay.
            ages=[t-v['estimate_ns'] for v in use_views if v['estimate_ns'] is not None]
            age=max(ages) if len(ages)==len(views) else None
            delta=max(v['clock_uncertainty_ns'] for v in views)
            if age is not None and age<=250*MS<age+delta:errors.append('clock_uncertain')
            if any(v['clock_uncertainty_ns']>MS for v in views):errors.append('clock_unbounded')
            if any(v['refs']['imu']['status']!='ok' for v in views):errors.append('no_current_imu')
            raw=[q for v in views for q in v['refs'].values()]
            triple=all(q['status']=='ok' for q in raw)
            strict=triple and all(q['previous_host_gap_ns'] is not None and q['previous_host_gap_ns']<=20*MS
                and q['previous_board_gap_ns'] is not None and 0<q['previous_board_gap_ns']<=lim*MS
                for v in views for k,lim in [('imu',10),('state',4),('target',4)] for q in [v['refs'][k]])
            labels=[f[tagpath[mode]] for f in timed['views']]
            new[mode]=dict(ready_ns=t,age_ns=age,conversion_ns=delta,gap_ns=gap,invalid=errors,triple=triple,
               strict=strict,alarm=any(f['alarm'] for f in labels),near=sum(f['near'] for f in labels),
               uncertain=sum(f['uncertain'] for f in labels),obstacle=any('obstacle' in f['alarm_reasons'] for f in labels))
        rows.append(new)
    require(not by_id,'lost rows')
    stats={k:summary(rows,k) for k in tagpath}
    stats.update(min_nonpair_ms=min_cross/MS,changed=sum(r['raw_changed'] for r in rows),
        clocks_restored=sum(bool(r['legacy']['invalid']) and not r['full']['invalid'] for r in rows),
        valid_both_person=sum(not r['first']['invalid'] and not r['full']['invalid'] and
                bool(r['first']['near'] or r['first']['uncertain']) and
                bool(r['full']['near'] or r['full']['uncertain']) for r in rows),
        person_not_in_first=sum(bool(r['full']['near'] or r['full']['uncertain']) and not
                                (r['first']['near'] or r['first']['uncertain']) for r in rows),
        first_lead_ms=describe([(r['full']['ready_ns']-r['first']['ready_ns'])/MS for r in rows]),
        transport_lead_ms=describe([(r['serial']['ready_ns']-r['full']['ready_ns'])/MS for r in rows]))
    return rows,stats,clocks


def ticks(samples,start,end,phase):
    """Count latest-age and stream integrity. Loss latches invalid until explicit external reset."""
    ready=np.array([r['ready_ns'] for r in samples],dtype=np.int64)
    require((np.diff(ready)>=0).all() and ready[0]<=start,'queue order')
    ts=np.arange(start+phase*MS,end,20*MS,dtype=np.int64)
    idx=ready.searchsorted(ts,'right')-1
    output_age=np.array([r['age_ns'] if r['age_ns'] is not None else -1 for r in samples])
    conversion=np.array([r['conversion_ns'] for r in samples])
    age=ts-ready[idx]+output_age[idx]
    known=output_age[idx]>=0
    failures=np.r_[0,np.cumsum([bool(r['invalid']) for r in samples])]
    prev=np.r_[0,idx[:-1]+1] if len(ts) else []
    clear=(failures[idx+1]==failures[prev]) & (failures[idx+1]==failures[idx])
    valid=known&clear&(age+conversion[idx]<=250*MS)&(ts-ready[idx]<=250*MS)
    return dict(ticks=len(ts),fresh_ticks=int(sum(valid)),prefix_ticks=int(np.cumprod(valid).sum()),
                fresh_plus10=int(sum(valid&(age+conversion[idx]<=240*MS))),
                fresh_plus20=int(sum(valid&(age+conversion[idx]<=230*MS))),
                age_unknown=int(sum(~known)),age_only=int(sum(known&(age<=250*MS))),
                longest_fresh=longest(valid))


def run(root,folder):
    summary_all={}
    phase_rows=[]
    for tag in ('current','old'):
        rows,stats,clocks=compile_rows(root,folder,tag)
        stats['imu_check']=originals(folder,tag,clocks)
        profiles=jsonl(folder/(tag+'.jsonl'))
        groups=defaultdict(list)
        prior=None
        for row,p in zip(rows,profiles,strict=True):
            if not prior or row['boot']!=prior['boot']:last=0
            starts,gpu,alarm,last=timing(p['rx'],p['decode_ns'],last,last,p['early_ns'],p['full_ns'])
            x=row['full']
            lag=last-x['ready_ns']
            require(lag>=0 and row['serial']['ready_ns']>=last,'overlap reversal')
            single=dict(x,ready_ns=last,age_ns=x['age_ns']+lag if x['age_ns'] is not None else None,
                gap_ns=last-prior['single']['ready_ns'] if prior and row['window']==prior['window'] else 0)
            issues=[q for q in x['invalid'] if q not in ('age','gap','clock_uncertain')]
            if single['gap_ns']>250*MS:issues.append('gap')
            if single['age_ns'] is not None and single['age_ns']+x['conversion_ns']>250*MS:issues.append('age')
            single['invalid']=issues
            row['single']=single
            groups[row['window']].append(row)
            prior=row
        stats['single']=summary(rows,'single')
        modes=('serial','single','full','first')
        for window,part in groups.items():
            start=part[0]['serial']['ready_ns']
            end=part[-1]['rx_ns']
            if end<=start:continue
            for mode in modes:
                seq=[r[mode] for r in part]
                for phase in range(20):
                    phase_rows.append(dict(session=tag,window=window,phase_ms=phase,mode=mode,
                         t0_ns=start,t1_ns=end,**ticks(seq,start,end,phase)))
        stats['ticks']={}
        for mode in modes:
            tab=[r for r in phase_rows if r['session']==tag and r['mode']==mode]
            totals={k:int(sum(r[k] for r in tab)) for k in
                    ('ticks','fresh_ticks','prefix_ticks','fresh_plus10','fresh_plus20','age_only','age_unknown')}
            stats['ticks'][mode]=dict(**totals,pct=100*totals['fresh_ticks']/totals['ticks'],
                high=max(r['longest_fresh'] for r in tab),max_prefix=max(r['prefix_ticks'] for r in tab),
                phases=len(tab),continuous=sum(r['prefix_ticks']==r['ticks'] for r in tab))
        lines(folder/(tag+'_queue.jsonl'),rows)
        if tag=='old':
            q=[r for r in rows if r['raw_changed']]
            stats['tail']=dict(batches=[r['batch']for r in q],
               new=summary(q,'full'),legacy=summary(q,'legacy'))
            event=rows[1403]
            stats['batch1403']=event
            labels=[]
            with (root/'标签复核/逐条复核.csv').open(encoding='utf-8-sig') as f:
                for l in csv.DictReader(f):
                    b=rows[int(l['batch'])]
                    labels.append(dict(**l,full_issues=','.join(b['full']['invalid']),
                                      early_issues=','.join(b['first']['invalid']),
                                      restored=b['raw_changed'] and not b['full']['invalid']))
            csv_write(folder/'label_check.csv',labels)
            stats['labels']=dict(n=len(labels),old_invalid=sum(q['verdict']=='invalid' for q in labels),
                    output_invalid=sum(bool(q['full_issues']) for q in labels),
                    recovered=sum(q['restored'] for q in labels))
        print(tag,stats['ticks'],flush=True)
        summary_all[tag]=stats
    csv_write(folder/'ticks.csv',phase_rows)
    write(folder/'report.json',summary_all)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
