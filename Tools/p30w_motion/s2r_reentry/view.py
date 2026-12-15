"""Synchronized, offline comparison of 24 pairs of synthetic depth approaches."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from s2r_crossing.view import require, read, runs, sha

SITES = ('U801','U826','U812','U825')
KINDS = ('avoid_left','avoid_right')
PHASES = (100,900,1800)
MODES = ('forecast','reference')
END = 20000
N = END // 20
T = np.arange(N) * 20


def quiet(moving, end):
    """First 20 ms interval after the last active interval before the checked horizon."""
    require(0 < end <= len(moving)*20, 'incomplete motion evidence')
    active = np.flatnonzero(moving[:int(np.ceil(end/20))])
    return (int(active[-1])+1)*20 if active.size else 0


def first(periods):
    return periods[0][0] if periods else None


def bearing(q):
    w,x,y,z = q[:,3:7].T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def intrusion(c, body, extended):
    """Synthetic target in the rolling body frame. First and return visits at 0.5 ms."""
    require(body.shape == (END*2+1,7) and np.isfinite(body).all(), 'dense clock')
    t = np.arange(END*2) * .5 - c['reference']
    live = ((t>=(-3648 if extended else -1648)) & (t<1440)) | ((t>=2540) & (t<3980))
    l = np.where(t < 0, -.72 + t*.000625, np.where(t<1440, t*.001-.72, 3.26-t*.001)) * c['side']
    x,y,h = c['anchor']
    a = x + c['distance']*np.cos(h) - l*np.sin(h) - body[:-1,0]
    b = y + c['distance']*np.sin(h) + l*np.cos(h) - body[:-1,1]
    theta = bearing(body[:-1])
    f = np.round(a*np.cos(theta)+b*np.sin(theta),2)
    lateral = np.round(b*np.cos(theta)-a*np.sin(theta),2)
    inside = live & (f>=-.4) & (f<=1.9) & (np.abs(lateral)<=.84)
    return (np.asarray(runs(inside)) / 40).tolist(), inside


def depth(site, frames, audit, link):
    """At each controller tick take the last delivered wide and retained near-field reading."""
    require(len(audit)>=N and len(link)>=N, 'depth truncated')
    t = np.arange(len(frames))*50-120
    require(all(f[0]==site and f[1]==stamp and f[2]==stamp+80
                and f[5]==(f[6]=='ok' and (f[7] or f[8]))
                for f, stamp in zip(frames,t)), 'camera clock or labels')
    ix = (t+80).searchsorted(T, side='right')-1
    require(np.all(ix>=0) and np.max(T-t[ix])<=140, 'stale image')
    require(all(a[0]==b[0]==ms and a[1]==j+1 and a[3]==b[1]==t[j]
                for ms,j,a,b in zip(T,ix,audit,link)), 'read clock')
    valid = [frames[j] for j in ix]
    wide = runs([bool(f[5]) for f in valid])
    near = runs([not r[2] and r[3] is None for r in link[:N]])
    uncertain = runs([a[4] is not None or b[3] is not None for a,b in zip(audit[:N],link[:N])])
    outer = runs([bool(f[7]) and f[6]=='ok' for f in valid])
    return dict(wide=wide, near=near, outer=outer, uncertain=uncertain)


def pauses(events, forecast):
    stamps = np.array([e['ms'] for e in events])
    require(stamps[0]==0 and (np.diff(stamps)>0).all() and (stamps%20==0).all()
            and all(('pre_forecast' in e)==forecast for e in events), 'graph mode or time')
    ix = stamps.searchsorted(T, side='right')-1
    flag = np.array([e.get('pre_forecast', False) and not e['permit'] for e in events])
    graph = np.array([e['permit'] for e in events])
    return runs(flag[ix]), runs(graph[ix])


def record(root, cfg, rec):
    batch,site,kind,mode,_,_,_ = rec['episode']
    c = cfg['conditions'][kind][site]
    folder = root/batch/'medium'/kind/'lookout'
    def f(suffix):
        return folder/(site+'-'+suffix)
    review, = folder.rglob(site+'_sr9_flat_clean/review.json')
    trace = review.with_name('trace.npz')
    result = review.parents[1]/'result.json'
    hold = review.parents[1]/'hold.npz'
    j, r = read(review),read(result)
    raw = read(f('run.json'))
    checksum = sha(trace)
    require(raw==rec['rec']['record'] and rec['rec']['job']==[batch,'medium',site,kind,'lookout']
            and site==r['site']==raw['site']==j['layout'] and raw['kind']==kind
            and sha(f('body.npz'))==raw['pose'] and sha(f('visible.json'))==rec['events']
            and sha(f('link.json'))==rec['rec']['link'] and sha(f('wide.npz'))==rec['poses']
            and checksum==raw['record']['trace']==r['npz'] and sha(hold)==r['proof_sha']
            and sha(review)==r['decision'] and r['end']==j['reason']
            and r['map_sha']==cfg['maps'][site]['hash'] and r['ms']>=END, 'episode digest or identity')
    with np.load(f('body.npz')) as data, np.load(trace) as z, np.load(hold) as h:
        body = data['q']
        q = np.vstack((z['warm'][-1,:7], z['plant'][:N,:7]))
        np.testing.assert_array_equal(q,body[::40])
        speed, spin = h['peak_xy'][160:160+N],h['peak_spin'][160:160+N]
        cmd = z['command'][:N]
        require(len(speed)==len(spin)==len(cmd)==N and np.isfinite(speed+spin).all()
                and np.isfinite(cmd).all(), 'body evidence')
    visible = read(f('visible.json'))
    require(len(visible['frames'])==rec['captures'], 'depth count')
    row = depth(site,visible['frames'],visible['audit'],read(f('link.json')))
    row['pause'],row['grant'] = pauses(j['events'], mode=='forecast')
    row['zone'], inside = intrusion(c,body,rec['extended'])
    active = (speed>.01)|(spin>.05)
    row['moving'] = runs(active)
    row['request'] = runs(cmd.any(axis=1))
    stopped = quiet(active,c['reference']+3980)
    entry = first(row['zone'])
    bound = min(entry,c['reference']) if entry is not None else c['reference']
    overlap = .5*int(inside.reshape(N,40)[active].sum())
    poses = np.round(np.column_stack((q[:,:2],np.degrees(bearing(q)))),4).tolist()
    return dict(rows=row, entry=entry, quiet=stopped, lead=bound-stopped,
                overlap=overlap, trace=checksum, reason=j['reason'], poses=poses,
                count=len(j['checks']), extended=rec['extended'], geometry=rec['geometry'])


def roster(design, records):
    require(design['stage']=='matched' and design['device'] is False and 'formal' in design,
            'formal offline design only')
    expected = {(mode+str(p),s,k,mode,0,.55,False)
                for p in PHASES for s in SITES for k in KINDS for mode in MODES}
    jobs = [tuple(j) for j in design['jobs']]
    require(len(jobs)==len(expected) and set(jobs)==expected and
            jobs==[tuple(r['episode']) for r in records], 'missing or repeated episode')
    return {tuple(r['episode'][:3]):r for r in records}


def pair(root, design, records, site, phase, kind):
    a, b = (m+str(phase) for m in MODES)
    case = design['cases'][a]
    require(case==design['cases'][b] and case['offset']==phase and case['horizon']==END,
            'different configuration or clock')
    cfg = case['cfg']
    c = cfg['conditions'][kind][site]
    require(c['reference']==c['at']+c['start'] and c['target'] and c['distance']==1.4
            and c['side']==(-1 if kind=='avoid_left' else 1) and c['line_offset']==0,
            'different crossing')
    left, right = (record(root,cfg,records[m,site,kind]) for m in (a,b))
    require(left['geometry']==right['geometry'] and left['extended']==right['extended'], 'different approach')
    return dict(phase=phase,kind=kind,side=c['side'],anchor=c['anchor'],reference_ms=c['reference'],
                extended=left['extended'],forecast=left,reference=right)


def collect(root):
    root = Path(root)
    design = read(root/'设计.json')
    records = roster(design,read(root/'回执.json'))
    result = {}
    for s in SITES:
        scene = design['cases']['forecast100']['cfg']['maps'][s]
        require(all(scene==case['cfg']['maps'][s] for case in design['cases'].values()), 'site changed')
        result[s] = dict(name=scene['name'], cases=[pair(root,design,records,s,p,k)
                                                   for p in PHASES for k in KINDS])
    return result


def crosscheck(sites, path):
    """Independent join against a separately graded table. No effect on HTML contents."""
    with Path(path).open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    local = {(mode+str(case['phase']),site,case['kind']):case[mode]
             for site,layout in sites.items() for case in layout['cases'] for mode in MODES}
    require(len(rows)==len(local)==48, 'grade coverage')
    for row in rows:
        key = (row['batch'],row['site'],row['kind'])
        require(key in local, 'unmatched grade')
        rec = local.pop(key)
        require(row['trace']==rec['trace'] and row['reason']==rec['reason'], 'trace or outcome')
        for name, val in dict(wide_ms=first(rec['rows']['wide']), near_ms=first(rec['rows']['near']),
                              veto_ms=first(rec['rows']['pause']), entry_ms=rec['entry'],
                              body_fixed_ms=rec['lead'],body_overlap_ms=rec['overlap']).items():
            actual = float(row[name]) if row[name] else None
            require(val==actual, f'{key} {name} mismatch {val} {actual}')
    return len(rows)


def render(sites):
    data = json.dumps(sites,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    require(template.count('@@DATA@@')==1, 'evidence slot')
    return template.replace('@@DATA@@', data)


if __name__=='__main__':
    page = render(collect(sys.argv[1]))
    with Path(sys.argv[2]).open('x',encoding='utf8') as f:
        f.write(page)
