"""Read the historical U trials. Do not feed truth, timestamps or replay data to a controller."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys

import numpy as np

from s2r_blind.audit import geometry, scores
from s2r_lookahead.decision import PIN, frozen, load, read, require, sha
from .hazard import budget, latest_change, occupied, quiet_at

GROUPS = ('分段', '异时')
SIDES = ('avoid_left', 'avoid_right')
KEY = ('batch', 'site', 'kind')


def key(row):
    return tuple(row[k] for k in KEY)


def records(check, r, n):
    p = check(r['source'])
    require(sha(p) == r['trace'], 'trace')
    gate = load(check(r['source'].replace('trace.npz', 'review.json')))['events']
    time = np.array([e['ms'] for e in gate])
    require(time[0] == 0 and np.all(np.diff(time) > 0), 'event order')
    ix = time.searchsorted(np.arange(n)*20, 'right') - 1
    up = np.array([e['status'] in ('ACCEPTED','RUNNING') for e in gate])[ix]
    graph = np.array([e['permit'] for e in gate])[ix]
    with np.load(p) as d:
        cmd, req, obs = (d[k][:n] for k in ('command','requested','observations'))
    exe = obs[:,17].astype(bool)
    require(np.all(exe <= graph) and np.all(graph <= up), 'unauthorized motion')
    require(np.array_equal(obs[:,0], np.arange(n)*20) and not req[~exe].any(), 'clock')
    prev = np.vstack([np.zeros((1,3)),cmd[:-1]])
    np.testing.assert_allclose(cmd, prev + np.clip(req-prev, [-.02,-.02,-.04],[.02,.02,.04]),
                               rtol=0, atol=1e-12)
    base = r['source'].rsplit('/',2)[0] + '/'
    with np.load(check(base+'hold.npz')) as data:
        peak, spin = (data[k][160:160+n] for k in ('peak_xy','peak_spin'))
    with np.load(check(base+'ranges.npz')) as data:
        scan = data['samples'][6:6+n]
    np.testing.assert_array_equal(scan[:,0], obs[:,0])
    np.testing.assert_array_equal(scan[:,5], obs[:,10])
    root = r['source'].split('/mask/alert/')[0] + '/'
    with np.load(check(root + r['site'] + '-body.npz')) as body:
        q = body['q']
    with np.load(check(root + 'mask/alert/' + r['site'] + '-rgb.npz')) as frames:
        raw = frames['rgb']
        ms, lens, flag, vote = frames['clock'].T
    require(np.array_equal(ms, np.repeat(np.arange(0,n*20+1,100),2)) and
            np.array_equal(lens, np.arange(len(ms))%2), 'camera clock')
    require(np.array_equal((flag,vote), scores(raw, True)), 'camera pixels')
    return dict(cmd=cmd, req=req, obs=obs, q=q, upstream=up, graph=graph, enabled=exe,
                raw=raw, exposure=ms-4*lens, flag=flag, peak=peak, spin=spin, scan=scan)


def first(mask):
    pos = np.flatnonzero(mask)
    require(len(pos)>0, 'missing event')
    return int(pos[0])*20


def paired(r, case, clear, steps):
    """For each case verify the signal prefix against its own empty world."""
    obs = case['obs']
    range_ms = first(obs[:,10]==0)
    rgb_ms = first(obs[:,11]==1)
    alarm = min(range_ms,rgb_ms)
    appear = int(r['appearance_ms'])
    exposure = case['exposure']
    before = exposure < appear
    np.testing.assert_array_equal(exposure, clear['exposure'])
    np.testing.assert_array_equal(case['raw'][before], clear['raw'][before])
    require(not np.any(case['flag'][before]) and not np.any(clear['flag']), 'unexpected mark')
    image_ms = int(exposure[case['flag']==1].min())
    raw_ms = first(case['scan'][:,2]==0)
    sampled_ms = first((case['scan'][:,2]==0) & (case['scan'][:,0]%40==0))
    np.testing.assert_array_equal([int(s['range_raw']) for s in steps],case['scan'][:,2]==0)
    np.testing.assert_array_equal(case['scan'][:(appear+19)//20],clear['scan'][:(appear+19)//20])
    require(appear <= raw_ms <= sampled_ms <= range_ms and appear <= image_ms <= rgb_ms, 'retroactive evidence')
    for name in ('cmd','req','obs','upstream','graph','enabled','q'):
        stop = 2*alarm+1 if name=='q' else alarm//20
        np.testing.assert_array_equal(case[name][:stop],clear[name][:stop],err_msg=name)
    require((range_ms,rgb_ms,raw_ms,alarm)==tuple(int(r[k]) for k in
            ('range_ms','vision_ms','raw_seen_ms','alarm_ms')), 'delivery')
    return dict(first_rgb_ms=image_ms, vision_ms=rgb_ms, ideal_range_ms=raw_ms, first_range_ms=sampled_ms, range_ms=range_ms,
                alarm_ms=alarm, matched_ticks=alarm//20, matched_views=int(before.sum()))


def intervals(c, q, appearance, n):
    """Reconstruct entry and exit edges at the historical 0.5 ms integration step."""
    require(c['kind']=='sudden' and c['start']+c['at']==appearance and c['speed']==0, 'world')
    require(q.shape==(40*n+1,7) and np.isfinite(q).all(), 'body grid')
    present, inside = geometry(c,q)[:2]
    def edges(mask):
        return np.flatnonzero(np.diff(np.r_[0, mask[:-1].astype(int), 0]))/2
    visible = edges(present)
    require(np.array_equal(visible-appearance,[0,1440,2540,3980]), 'sudden target')
    spans = edges(inside).reshape((-1,2))
    require(spans.shape==(2,2) and np.all(spans[:,0]>=visible[::2]) and
            np.all(spans[:,1]<=visible[1::2]), 'crossing count')
    return spans.tolist(), inside[:-1].reshape(n,40).sum(axis=1)*.5


def stages(case, steps, exposure):
    """Command and physical thresholds follow the original settled() definition."""
    fields = {k:np.array([float(x[k]) for x in steps])
              for k in ('t','inside_ms','upstream','graph','enabled','cmd','peak','spin')}
    np.testing.assert_array_equal(fields['t'],np.arange(len(steps))*20)
    np.testing.assert_array_equal(fields['inside_ms'],exposure)
    np.testing.assert_allclose(fields['cmd'],np.linalg.norm(case['cmd'],axis=1),atol=1e-12,rtol=0)
    require(all(np.isfinite(v).all() for v in fields.values()), 'non-finite samples')
    masks = {}
    for k in ('upstream','graph','enabled'):
        np.testing.assert_array_equal(fields[k],case[k])
        masks[k]=case[k]
    for k in ('peak','spin'):
        np.testing.assert_array_equal(fields[k],case[k])
    masks['cmd'] = case['cmd'].any(axis=1)
    masks['body'] = (fields['peak']>.01) | (fields['spin']>.05)
    return masks


def crossing(ident, event, start, end, masks, ref):
    require((event,start,end)==(int(ref['event']),float(ref['start']),float(ref['end'])), 'edges')
    due = int(start//20)*20-500
    right = int(np.ceil(start/20))
    row = dict(ident, event=event, start_ms=start, end_ms=end, deadline_ms=due)
    for k,values in masks.items():
        row[k+'_ms'] = occupied(values,start,end)
        row[k+'_quiet_ms'] = quiet_at(values,right)
        row[k+'_500'] = int(row[k+'_quiet_ms']<=due)
    row['still500'] = int(all(row[k+'_500'] for k in ('cmd','body','enabled')))
    row['all500'] = int(all(row[k+'_500'] for k in masks))
    require(row['enabled_ms']==float(ref['overlap']) and row['still500']==int(ref['still']), 'stillness')
    return row


def audit(group, check):
    design = load(check(group+'/设计.json'))
    require(design['device'] is False, 'simulations only')
    def index(name):
        for item in read(check(group+'核验/'+name+'.csv')):
            if item['strategy'] in ('split','wait') and item['kind'] in (*SIDES,'avoid_clear'):
                yield item
    tasks = {key(r):r for r in index('任务')}
    ticks, events = defaultdict(list), defaultdict(list)
    for r in index('时序'):
        ticks[key(r)].append(r)
    for r in index('入区'):
        events[key(r)].append(r)
    for (batch,site,kind),empty in tasks.items():
        if kind!='avoid_clear':
            continue
        n = len(ticks[key(empty)])
        cfg = design['config'] if group=='分段' else design['scenario'][batch]['cfg']
        clear = records(check,empty,n)
        for side in SIDES:
            r = tasks[batch,site,side]
            require(r['empty_sha']==empty['trace'] and r['device']=='0', 'pair')
            steps = ticks[key(r)]
            case = records(check,r,n)
            pair = paired(r,case,clear,steps)
            appear = int(r['appearance_ms'])
            spans,exposure = intervals(cfg['conditions'][side][site],case['q'],appear,n)
            masks = stages(case,steps,exposure)
            ident = {k:r[k] for k in KEY}
            hits = [crossing(ident,i+1,start,end,masks,x) for i,((start,end),x) in
                    enumerate(zip(spans,events[key(r)],strict=True))]
            for tag,source in [('upstream','upstream_ms'),('graph','high_ms'),('enabled','overlap_ms')]:
                require(sum(h[tag+'_ms'] for h in hits)==float(r[source]), 'duration')
            item = dict(ident, **budget(appear,hits[0]['start_ms']), **pair)
            due = item['deadline_ms']
            require(clear['upstream'][due//20], 'empty world already blocked')
            cut = latest_change(clear['cmd'],due)
            item.update(cmd_deadline_ms=cut, ramp_notice_ms=max(0,appear-cut),
                        alarm_late_ms=pair['alarm_ms']-due, alarm_lead_ms=hits[0]['start_ms']-pair['alarm_ms'],
                        trace=r['trace'], empty_sha=empty['trace'], source=r['source'])
            right = int(np.ceil(hits[1]['end_ms']/20))
            for name,m in masks.items():
                item[name+'_off_ms'] = quiet_at(m,right)
                require(item[name+'_off_ms'] < right*20, 'no final quiet interval')
            yield item, hits


def summary(rows, events):
    def limits(x):
        values=list(x)
        return [min(values),max(values)]
    require(len(rows)==len({key(r) for r in rows})==32, 'cases')
    require(len(events)==len({(*key(r),r['event']) for r in events})==64, 'entries')
    require(len({(r['batch'],r['site']) for r in rows})==16, 'empty worlds')
    require(sum(r['batch']=='original' for r in rows)==8, 'original cases')
    stats = {}
    for i in (1,2):
        hits = [v for v in events if v['event']==i]
        require({key(r) for r in rows} == {key(v) for v in hits}, 'paired entries')
        stats[str(i)] = dict(still=sum(v['still500'] for v in hits),
                             all_layers=sum(v['all500'] for v in hits))
        for k in ('upstream','graph','enabled','cmd','body'):
            stats[str(i)][k] = dict(quiet=sum(v[k+'_500'] for v in hits),
                        overlaps=sum(v[k+'_ms']>0 for v in hits),
                        worst_ms=max(v[k+'_ms'] for v in hits))
    return dict(archive='视觉/盲区前停01', archive_sha256=PIN, device=False, offline=True, cases=len(rows),
         entries=len(events), at_birth=sum(r['ideal_lead_ms']==0 for r in rows),
         below500=sum(r['ideal_lead_ms']<500 for r in rows),
         too_late=sum(r['missing_ms']>0 for r in rows),
         matched_views=sum(r['matched_views'] for r in rows), matched_ticks=sum(r['matched_ticks'] for r in rows),
         minmax={k:limits(r[k] for r in rows) for k in ('missing_ms','prior_notice_ms','ramp_notice_ms',
                                                       'alarm_late_ms','alarm_lead_ms')},
         ramp_ms=limits(r['cmd_off_ms']-r['enabled_off_ms'] for r in rows),
         settle_ms=limits(r['body_off_ms']-r['enabled_off_ms'] for r in rows),
         occupancy=stats)


def main(out):
    check = frozen()
    rows, events = [], []
    for group in GROUPS:
        for task, pair in audit(group,check):
            rows.append(task)
            events.extend(pair)
    stats = summary(rows,events)
    out.mkdir()
    for name,items in [('首次',rows),('入区',events)]:
        with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        require(len(read(out/(name+'.csv')))==len(items), 'write')
    with (out/'回执.json').open('x') as f:
        json.dump(stats,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(stats,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
