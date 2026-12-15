"""Offline timing sensitivity. No control or transport. No images written."""
from pathlib import Path
import csv
import json
from collections import Counter
from functools import lru_cache

import numpy as np

from s2r_rgb import fresh
from s2r_rgb.inputs import GT, PRED, MS, V10, jsonl, require, sha, write
from s2r_rgb.labels import RESTART, key
from s2r_recheck import rgb_live, rgb_delivery
from s2r_recheck.rgb_clocks import reasons, LIMITS

HISTORY = fresh.LAB / 'P30W_仿真训练' / fresh.TAG / '视觉'
PASSAGE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_passage/main'
TABLE = '9f036c1ba5a8ff40d8d00e77ba228a5f8e4adc85e624eb1e673ffcfa361fa524'
LOG = 'dae28c334af3193fd8e3f97f5d59ad728c787338b44951e2d13ffb3589ed104f'
LIVE = '7f5e9e2f7fe7d8ef7557c34fa7728699bd0da20c7d51b50c9bc08be221b0f334'


def compare(source, deny, still, entry, distance, latency, older_age, links):
    """Times in ms. Move the trigger only, retaining the first recorded hold response."""
    require(0 <= source and 0 <= deny <= still and entry > 0 and
            (distance is None or distance >= 0) and 0 <= latency <= older_age, 'invalid timing')
    due_ns = round((source + latency) * MS)
    tick = 20 * ((due_ns + 20 * MS - 1) // (20 * MS))
    good = links and round(older_age * MS) + tick * MS - due_ns <= 250 * MS
    deadline = entry - (still - deny)
    return tick, deadline - tick, deadline - (min(distance, tick) if distance is not None else tick), good


def iou(a, b):
    def area(x):
        return max(0, x[2]-x[0]) * max(0, x[3]-x[1])
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / max(area(a)+area(b)-common, 1.e-9)


def match(labels, preds):
    """Maximum-cardinality bipartite assignment, favoring greater IoU when available."""
    assigned = {}
    def visit(i, used):
        candidates = sorted(range(len(preds)), key=lambda j: -iou(labels[i], preds[j]))
        for j in candidates:
            if j not in used and iou(labels[i], preds[j]) >= .5:
                used.add(j)
                if j not in assigned or visit(assigned[j], used):
                    assigned[j] = i
                    return True
        return False
    for i in range(len(labels)):
        visit(i, set())
    return {i:j for j,i in assigned.items()}


def table(dest, rows):
    with dest.open('x', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def spread(data):
    v = np.asarray(list(data), dtype=float)
    require(len(v) and np.isfinite(v).all(), 'missing or infinite')
    return {k:round(float(x),6) for k,x in zip(['min','p50','p95','max'], np.percentile(v,[0,50,95,100]))}


def evaluate(out, stream):
    # The full stored C boxes are usable only on exact rerun equality, including V10 and ego.
    source = V10 / 'predictions.jsonl.gz'
    require(sha(source) == PRED, 'old predictions')
    raw = jsonl(source)
    by_sha = {p['sha256']:p for p in raw}
    seen = [v for b in stream for v in b['views']]
    require(len(by_sha) == len(seen) == 4222 and all(
        v['exact'] and rgb_delivery.identity(v,p) and v['full'] == fresh.anonymous(p['V10'])
        for v,p in zip(seen,raw,strict=True)), 'historical V10 output drift')
    labels, stats = [], {}
    for name, path, digest, n in [('main','eval/labels.jsonl',GT,96),
                                  ('restart','v6/restart_review/labels.jsonl',RESTART,30)]:
        source = V10.parent / path
        require(sha(source) == digest, 'label set')
        counts = Counter()
        for l in jsonl(source):
            p = by_sha[l['sha256']]
            require(key(l) == key(p), 'label identity')
            v = p['V10']
            truth = l['obstacle']
            predicted = v['scene']['kind'] == 'obstacle'
            counts.update(frames=1, obstacle=int(truth), scene=int(predicted),
                          tp=int(truth and predicted), fp=int(predicted and not truth),
                          fn=int(truth and not predicted), tn=int(not truth and not predicted))
            result = dict(subset=name, camera=p['camera'], sequence=p['sequence'], segment=p['segment'],
                          idx=p['idx'], sha256=p['sha256'], obstacle=int(truth), scene=int(predicted),
                          alarm=int(v['alarm']), occupied=l.get('occupied'), clear=l.get('clear'),
                          boxes=None, hits=None, ignored=None, unmatched=None, missed=None, lane_status=None)
            if name == 'main':
                require(l['sequence']==p['sequence'] and l['boot_id']==p['boot_id']
                    and l['v4l2_mono_ns']/1.e9==p['pts'], 'clock')
                boxes = [person['bbox_xyxy'] for person in v['people']]
                hits = match(l['people'], boxes)
                remaining = set(range(len(boxes))) - set(hits.values())
                ignored = sum(any(iou(boxes[j], b)>=.5 for b in l['ignore']) for j in remaining)
                misses = len(l['people']) - len(hits)
                status = None
                if l['occupied']:
                    # Same convention as the archived study, first GT box denotes the occupant.
                    status = v['occupancy'][hits[0]]['status'] if 0 in hits else 'miss'
                    counts['occupied_'+status] += 1
                result.update(boxes=len(l['people']), hits=len(hits), ignored=ignored,
                              unmatched=len(remaining)-ignored, missed=misses, lane_status=status)
                counts.update(boxes=len(l['people']), people_detected=len(boxes), matched=len(hits),
                              ignored=ignored, unmatched=len(remaining)-ignored, missed=misses,
                              positive_frames=int(bool(l['people'])), clear=int(bool(l['clear'])),
                              clear_alarm=int(bool(l['clear']) and v['alarm']),
                              occupied=int(bool(l['occupied'])), occupied_alarm=int(bool(l['occupied']) and v['alarm']))
            labels.append(result)
        require(counts['frames']==n, 'label count')
        stats[name] = dict(counts)
    require(len({r['sha256'] for r in labels}) == 126, 'duplicate labels')
    for cam in fresh.CAMS:
        group = [r for r in labels if r['camera']==cam and r['subset']=='main']
        stats[cam] = {k:sum(r[k] for r in group) for k in ['boxes','hits','missed','unmatched']}
    table(out/'标签.csv', labels)
    return stats


@lru_cache(None)
def original(camera, segment):
    return jsonl(fresh.SOURCE/'同步影像'/camera/f'{segment:07d}.jsonl')


def collect(path, clocks, stream):
    replay = jsonl(path)
    require(len(stream) == len(replay) == 576 and len(clocks) == 1152, 'D missing frames')
    require(len({(r['base'], r['origin']) for r in replay}) == 1, 'replay epoch')
    entries = []
    prev = cpu = gpu = 0
    ready = Counter()
    for i,(job,r) in enumerate(zip(stream,replay,strict=True)):
        c = clocks[2*i:2*i+2]
        shift = r['origin'] - r['base']
        require(job['batch'] == i == r['batch'] and [s['host_ns'] for s in c] ==
                [x + shift for x in r['due']] == job['rx'], 'mismatched batch')
        rgb_live.validate('serial' if path.name == 'serial.jsonl' else 'async',
                          *[r[k] for k in ['due','arr','begin','end','infer','early','done']], prev)
        prev = r['done']
        decoded,infer,early,gpu = rgb_delivery.timing(job['rx'], job['decode_ns'], cpu, gpu,
                                                       job['early_ns'], job['full_ns'])
        cpu = max(a+b for a,b in zip(decoded,job['decode_ns']))
        result_ns = {'first':r['early'] + shift, 'full':r['done'] + shift, 'estimate':gpu}
        delta = max(s['clock_uncertainty_ns'] for s in c)
        oldest = min(s['estimate_ns'] for s in c)
        for j,(s,v,t) in enumerate(zip(c,r['views'],job['views'],strict=True)):
            raw = original(s['camera'],s['segment'])[s['idx']]
            require(s['camera'] == fresh.CAMS[j] and s['sequence'] == i+4473 == raw['sequence']
                and s['host_ns'] == raw['host_rx_mono_ns']
                and s['board_ns'] == raw['board_unix_ns'] == raw['v4l2_mono_ns']+raw['clock_offset_ns']
                and s['dequeue_ns'] == raw['board_dequeue_mono_ns'] - raw['v4l2_mono_ns']
                and s['clock_uncertainty_ns'] == raw['clock_uncertainty_ns'] and raw['v4l2_flags']==0x12001
                and s['estimate_ns']==s['raw_estimate_ns'] and s['origin_matches'], 'source mismatch')
            require(t['exact'] and v['exact'] and rgb_delivery.identity(s,v)
                    and rgb_delivery.identity(t,v) and t['first']==v['first']
                    and t['full']=={k:v['full'][k] for k in t['full']}, 'D output mismatch')
            s['exact'] = True
        strict = all(z['status']=='ok' and z['host_ns']<=s['host_ns'] and
                     0<=z['age_ns']<=LIMITS[k] and 0<(z['previous_board_gap_ns'] or 0)<=LIMITS[k] and
                     0<(z['previous_host_gap_ns'] or 0)<=20*MS
                     for s in c for k,z in s['refs'].items())
        values = {}
        for mode,output in result_ns.items():
            gap = output - ready[mode] if i else 0
            ready[mode] = output
            bad = reasons(c,output,gap)
            if not strict: bad.append('links')
            if output-oldest+delta>250*MS or delta>MS: bad.append('clock_or_age')
            values[mode+'_age_ms'] = (output-oldest+delta)/MS
            values[mode+'_eligible'] = int(not bad)
            values[mode+'_issues'] = '|'.join(bad)
        for j,(s,v) in enumerate(zip(c,r['views'],strict=True)):
            raw = original(s['camera'],s['segment'])[s['idx']]
            src, rx = s['estimate_ns'], s['host_ns']
            side = dict(camera=s['camera'], sequence=s['sequence'], batch=i, segment=s['segment'], idx=s['idx'],
                        sha256=s['sha256'], v4l2_ns=raw['v4l2_mono_ns'], dq_ns=raw['board_dequeue_mono_ns'],
                        board_ns=s['board_ns'], clock_uncertainty_ns=s['clock_uncertainty_ns'],
                        estimated_host_source_ns=src, host_ns=rx, pair_rx_ns=max(job['rx']),
                        queue_put_ns=r['arr'][j]+shift, decode_start_ns=r['begin'][j]+shift,
                        decode_end_ns=r['end'][j]+shift, infer_start_ns=r['infer']+shift,
                        first_ns=result_ns['first'], full_ns=result_ns['full'],
                        dq_ms=s['dequeue_ns']/MS, transit_ms=(rx-src-s['dequeue_ns'])/MS,
                        host_age_ms=(rx-src)/MS, host_pair_age_ms=(max(job['rx'])-src)/MS,
                        pair_skew_ms=abs(c[0]['board_ns']-c[1]['board_ns'])/MS,
                        pair_wait_ms=(max(job['rx'])-rx)/MS,
                        put_slip_ms=(r['arr'][j]-r['due'][j])/MS,
                        queue_ms=(r['begin'][j]-r['arr'][j])/MS,
                        decode_ms=(r['end'][j]-r['begin'][j])/MS,
                        wait_infer_ms=(r['infer']-r['end'][j])/MS,
                        infer_queue_ms=(r['infer']-max(r['end']))/MS,
                        first_infer_ms=(r['early']-r['infer'])/MS,
                        full_infer_ms=(r['done']-r['infer'])/MS,
                        profile_decode_ms=job['decode_ns'][j]/MS, profile_infer_ms=job['full_ns']/MS,
                        people=v['full']['people'], near=v['full']['near'], uncertain=v['full']['uncertain'],
                        first_people_risk=int(bool(v['first']['near'] or v['first']['uncertain'])),
                        alarm=int(v['full']['alarm']), first_alarm=int(v['first']['alarm']), **values)
            for mode,output in result_ns.items():
                side[mode+'_ms'] = (output-src)/MS
            parts = ('dq_ms','transit_ms','put_slip_ms','queue_ms','decode_ms','wait_infer_ms','full_infer_ms')
            require(abs(sum(side[k] for k in parts) - side['full_ms']) < 1e-6
                    and min(side[k] for k in parts)>=0, 'time accounting')
            entries.append(side)
    return entries


def stats(entries):
    by_side = {}
    for cam in fresh.CAMS:
        selected = [s for s in entries if s['camera']==cam]
        by_side[cam] = {k:spread(r[k] for r in selected) for k in entries[0] if k.endswith('_ms')}
    pairs = list(zip(entries[::2],entries[1::2],strict=True))
    counts = {k:sum(bool(a[k] or b[k]) for a,b in pairs)
              for k in ['alarm','first_alarm','people','near','uncertain',
                        'full_eligible','first_eligible','estimate_eligible']}
    counts['full_only_people_risk'] = sum(
        any(v['near'] or v['uncertain'] for v in p) and not any(v['first_people_risk'] for v in p)
        for p in pairs)
    # All integer 1-ms phases, previous usable pair remains current only up to its expiry.
    for mode in ['first','full']:
        delivered = np.asarray([a[mode+'_ns'] for a,b in pairs],dtype=np.int64)
        ok = np.asarray([a[mode+'_eligible'] for a,b in pairs],dtype=bool)
        age = np.rint(np.asarray([a[mode+'_age_ms'] for a,b in pairs])*MS).astype(np.int64)
        ticks = np.arange(delivered[0],delivered[-1],MS)
        idx = np.searchsorted(delivered,ticks,side='right') - 1
        active = ok[idx] & (ticks - delivered[idx] + age[idx] <= 250*MS)
        counts[mode+'_continuous_phases'] = sum(bool(active[i::20].all()) for i in range(20))
        counts[mode+'_tick_pct'] = round(float(100*active.mean()),3)
    return dict(cameras=by_side, pairs=counts)


def records():
    tasks = PASSAGE/'核验/任务.csv'
    decisions = PASSAGE/'实验/回执.json'
    require(sha(tasks)==TABLE and sha(decisions)==LOG, 'passage baseline changed')
    with tasks.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==400 and len(set(r['site'] for r in rows))==32, 'task scope')
    for row,s in zip(rows,json.loads(decisions.read_bytes()),strict=True):
        require(all(row[k]==s[k] for k in ['site','kind','arm','pose']), 'order')
        frames = PASSAGE/'实验'/s['kind']/s['arm']/'mask/alert'/(s['site']+'-rgb.npz')
        require(sha(frames)==s['record']['exposure'], 'changed simulated frames')
        with np.load(frames,allow_pickle=False) as n:
            timeline = n['clock']
        flagged = timeline[timeline[:,3]>0]
        source = camera = None
        if len(flagged):
            t,j,raw,flag = map(int,flagged[0])
            require(j in (0,1) and flag==1 and int(row['vision_ms'])==t+80, 'trigger mismatch')
            source, camera = t-4*j, ('video2','video0')[j]
        else:
            require(not row['vision_ms'], 'missing recorded trigger')
        if row['phase']=='empty': reason = 'empty'
        elif not row['entry_ms']: reason = 'no_entry'
        elif row['episodes']!='1': reason = 'multiple_entries_unpaired'
        else:
            reason = 'matched'
            require(row['holds']=='1' and row['stable_margin_ms'] and source is not None
                    and int(row['deny_ms'])==int(row['alarm_ms'])==
                        min(int(row['vision_ms']),int(row['range_ms']))
                    and int(row['deny_ms'])<=float(row['entry_ms'])<int(row['resume_ms'])
                    and float(row['stable_margin_ms'])==float(row['entry_ms'])-int(row['stable_ms']),
                    'ambiguous reference edge')
        keep = 'site kind phase route speed slot episodes entry_ms deny_ms vision_ms range_ms stable_ms stable_margin_ms'.split()
        yield dict(**{k:row[k] for k in keep},scope=reason,camera=camera,source_ms=source,
                   frame_hash=s['record']['exposure'])


def panel(rows, data, tag):
    # Same 576 unweighted historical profiles per case. No IID assumption, no sampling.
    sides = {cam:[z for z in data if z['camera']==cam] for cam in fresh.CAMS}
    require(all(len(v)==576 for v in sides.values()), 'profile scope')
    for row in rows:
        if row['scope']!='matched':
            continue
        v,r,d,s = (int(row[k]) for k in ('vision_ms','range_ms','deny_ms','stable_ms'))
        e = float(row['entry_ms'])
        source = row['source_ms']
        deadline = e - s + d
        row.update(stop_cost_ms=s-d, source_after_deny=int(source>d), deadline_ms=deadline, zero_margin_ms=deadline-source,
                   original_rgb_margin_ms=deadline-v, range_margin_ms=deadline-r)
        for mode in ('full','first','estimate'):
            if tag!='replay' and mode!='full':continue
            name = tag if tag!='replay' else mode
            profiles = sides[row['camera']]
            outcomes = [compare(source,d,s,e,r,f[mode+'_ms'],f[mode+'_age_ms'],f[mode+'_eligible'])
                        for f in profiles]
            tick, rgb, both, valid = np.asarray(outcomes).T
            valid = valid.astype(bool)
            result = dict(eligible=int(valid.sum()), rgb_ok=int(sum(rgb>=0)), any_ok=int(sum(both>=0)),
                          valid_rgb_ok=int(sum(valid & (rgb>=0))),
                          valid_any_ok=int(sum(valid & (both>=0))),
                          rgb_worst_ms=min(rgb),rgb_p50_ms=float(np.median(rgb)),rgb_best_ms=max(rgb),
                          any_worst_ms=min(both),any_p50_ms=float(np.median(both)),any_best_ms=max(both),
                          extra_p50_ms=float(np.median(tick-v)))
            row.update({name+'_'+k:x for k,x in result.items()})
    return rows


def summary(rows):
    subset = [r for r in rows if r['scope']=='matched']
    require(len(subset)==264,'scope shift')
    grouped = dict(total=subset, prior=[r for r in subset if not r['source_after_deny']],
                   after=[r for r in subset if r['source_after_deny']])
    for r in subset:
        grouped.setdefault(r['route']+'_'+r['speed'],[]).append(r)
    result = {}
    for key,group in grouped.items():
        n = len(group)
        bins = dict(tasks=n, original=sum(float(r['stable_margin_ms'])>=0 for r in group),
                    original_rgb=sum(r['original_rgb_margin_ms']>=0 for r in group),
                    zero=sum(r['zero_margin_ms']>=0 for r in group),
                    zero_best_ms=max(r['zero_margin_ms'] for r in group),
                    range_only=sum(r['range_margin_ms']>=0 for r in group), trials=n*576)
        for tag in ('full','first','estimate','archive','serial'):
            f = lambda k: [r[tag+'_'+k] for r in group]
            bins[tag] = dict(eligible=sum(f('eligible')),rgb_on_time=sum(f('rgb_ok')),
                             mixed_on_time=sum(f('any_ok')),rgb_valid=sum(f('valid_rgb_ok')),
                             mixed_valid=sum(f('valid_any_ok')),
                             rgb_all=sum(q==576 for q in f('rgb_ok')),
                             mixed_all=sum(q==576 for q in f('any_ok')),
                             rgb_best_ms=max(f('rgb_best_ms')), rgb_worst_ms=min(f('rgb_worst_ms')),
                             mixed_best_ms=max(f('any_best_ms')), mixed_worst_ms=min(f('any_worst_ms')),
                             rgb_medians=spread(f('rgb_p50_ms')),mixed_medians=spread(f('any_p50_ms')),
                             extra_medians=spread(f('extra_p50_ms')))
        result[key] = bins
    return result


def run(src, out):
    from .eyes_report import render
    archive = HISTORY/'实速回放01/async.jsonl'
    clocks = HISTORY/'交付复核01/current_clocks.jsonl'
    protocol = V10.parent/'protocol.json'
    require(sha(protocol)=='5940e4ad76d64aa99f47af916cbc6abd0b32445de7c53b08a0338573a286bdbd'
            and sha(archive)==LIVE and sha(clocks)==rgb_live.CLOCK, 'archival input changed')
    cfg = json.loads(protocol.read_bytes())
    require(cfg['person_iou']==.5 and cfg['min_recall']==.95, 'evaluation convention')
    profile = json.loads((src/'复测/profile.json').read_bytes())
    live = json.loads((src/'实速/run.json').read_bytes())
    require(profile['v10']==live['frozen']==fresh.LOCK and profile['code']==sha(Path(rgb_delivery.__file__))
            and live['code']==sha(Path(rgb_live.__file__)) and live['source_npz']==fresh.NPZ, 'execution fingerprint')
    inputs = [archive,clocks,protocol,V10/'predictions.jsonl.gz',V10.parent/'eval/labels.jsonl',
              V10.parent/'v6/restart_review/labels.jsonl',V10/'verified.json']
    for relative,digest in live['files'].items():
        raw = fresh.SOURCE/relative
        require(sha(raw)==digest, 'archival source changed')
        inputs.append(raw)
    streams = {}
    for tag in ('current','old'):
        results = src/'复测'/(tag+'.jsonl')
        checks = profile['streams'][tag]
        require(sha(results)==checks['sha256'] and checks['different']==0, 'profile drift')
        streams[tag] = jsonl(results)
        require(len(streams[tag])==checks['n'], 'profile size')
    frames = jsonl(clocks)
    require(len(frames)==1152 and len({v['sha256'] for v in frames})==1152
            and not {v['sha256'] for v in frames}.intersection(
                v['sha256'] for b in streams['old'] for v in b['views']), 'image overlap')
    out.mkdir(exist_ok=True, parents=True)
    labels = evaluate(out,streams['old'])
    data, views = {}, {}
    tasks = list(records())
    for tag,path in [('replay',src/'实速/async.jsonl'),('serial',src/'实速/serial.jsonl'),('archive',archive)]:
        panel_frames = collect(path,frames,streams['current'])
        views[tag] = stats(panel_frames)
        if tag == 'replay':
            table(out/'帧.csv',panel_frames)
            data['invalid'] = [dict(sequence=s['sequence'], reason=s['full_issues'])
                               for s in panel_frames[::2] if not s['full_eligible']]
        panel(tasks,panel_frames,tag)
    schema = list(max(tasks,key=len))
    for r in tasks:
        for k in schema:r.setdefault(k,None)
    require(len({tuple(r) for r in tasks})==1,'table format')
    table(out/'任务.csv',tasks)
    data.update(labels=labels, scope=dict(Counter(r['scope'] for r in tasks)), summaries=summary(tasks),
                wall_time=views, device=profile['gpu'], source={str(path.relative_to(fresh.LAB)):sha(path) for path in inputs},
                passage_table=TABLE, passage_receipts=LOG, v10=fresh.LOCK, gpu_outputs={
                    str(p.relative_to(src)):sha(p) for parent in ['复测','实速'] for p in sorted((src/parent).glob('*'))},
                dependencies={str(p.relative_to(Path(__file__).resolve().parents[1])):sha(p) for p in [
                    Path(m.__file__).resolve() for m in [fresh,rgb_live,rgb_delivery]]})
    write(out/'核对.json',data)
    with (out/'结论.md').open('x') as f:f.write(render(data))
    print('V10 JPEG verification OK. D=1152 C=4222 labelled=126. 400 tasks.',data['scope'])


if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
