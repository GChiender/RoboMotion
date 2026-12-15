"""Pair all pre-declared branches, preserving failed pilots and fixed-window checks."""
from pathlib import Path
from collections import Counter
import json,csv,sys
import numpy as np
from . import brake_run as run, brake
from s2r_lighting import settle_run as previous


def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(path):
    table={}
    for f in sorted(path.glob('W*.json')):
        for row in json.loads(f.read_text()):
            key=(row['site'],row['arm'])
            run.require(f.stem==key[0] and key not in table,'unexpected branch')
            table[key]=row
    return table


def ingest(path,sites):
    stages=dict(run.STAGES,formal=run.FORMAL)
    pilot=[];formal=[];observed={}
    repeat=load(path)
    for group,arms in stages.items():
        pairs=[(site,a) for site in (sites if group=='formal' else run.PILOT) for a in arms]
        batch=repeat or load(path/('.'+group))
        if not repeat:run.require(set(pairs)==set(batch),'partial stage '+group)
        for key in pairs:
            item=batch[key]
            run.require(observed.setdefault(key,item)==item,'different repeat of same prefix')
            if group=='formal':
                formal.append(item)
            else:
                pilot.append(dict(round=group,**item))
    if repeat:run.require(set(repeat)==set(observed),'unexpected repeat')
    return pilot,formal,len(observed)


def summarize(rows):
    return dict(n=len(rows),prefixes=len(set(r['body_sha'] for r in rows)),
                continuity=sum(r['passed'] for r in rows),
                losses=[r['site'] for r in rows if not r['passed']],
                original_start_continuity=sum(r['common_ok'] for r in rows),
                maxima={k:max(r[k] for r in rows) for k in (
                    'net','confirmed','excursion','confirmed_excursion','same_start_net',
                    'same_confirm_net','peak','confirmed_peak','common_confirm_peak','spin',
                    'delay_ms','wheel_vel','wheel_ff','wheel_effort','drift','max_edit')})


def pair(base,candidate,archive):
    run.require(base['site']==candidate['site']==archive['site'],'site')
    for k in ['zero_ms','seen_ms','restart_ms']:
        run.require(base[k]==candidate[k]==int(archive[k]),'clock')
    for key,ref in [('net','net_mm'),('confirmed','confirmed_net_mm'),('peak','peak_mm_s'),
                    ('confirmed_peak','confirmed_peak_mm_s'),('spin','peak_spin_rad_s')]:
        np.testing.assert_allclose(base[key],float(archive[ref]),rtol=0,atol=1.e-9)
    run.require(base['quiet_ms']==int(archive['quiet_ms']) and
                base['passed']==int(archive['continuity']),'archive gate')
    run.require(candidate['first_ms']==base['zero_ms']+480 and
                candidate['last_ms']==base['zero_ms']+2780 and
                candidate['edited']==116 and candidate['last_ms']<candidate['restart_ms'],'causal support')
    run.require(candidate['max_edit']<=.024+1.e-12 and candidate['wheel_vel']==0 and
                candidate['wheel_ff']==0 and candidate['drift']==0,'leg-only')
    row={k:archive[k] for k in ('site','label','family','provider','same_prefix','trace_sha')}
    row.update(arm=candidate['arm'],pilot=int(base['site'] in run.PILOT),
               seen_ms=base['seen_ms'],zero_ms=base['zero_ms'],first_ms=candidate['first_ms'],
               last_ms=candidate['last_ms'],restart_ms=base['restart_ms'],
               later_ms=candidate['delay_ms']-base['delay_ms'],
               delta_net_mm=candidate['net']-base['net'],
               delta_confirmed_mm=candidate['confirmed']-base['confirmed'])
    for prefix,r in [('base',base),('test',candidate)]:
        for key in ('quiet_ms','delay_ms','passed','peak','confirmed_peak','spin','net','confirmed',
                    'excursion','confirmed_excursion','confirm_path','wheel_effort','xy_bins','spin_bins'):
            row[prefix+'_'+key]=r[key]
    for key in ('common_ok','same_start_net','same_confirm_net','common_confirm_peak','edited','max_edit'):
        row[key]=candidate[key]
    return row


def score(path,out):
    sites=sorted(previous.inputs()[1])
    original=previous.WORK/'正式/环境.csv'
    with original.open(encoding='utf-8-sig') as f:
        archive={r['site']:r for r in csv.DictReader(f)}
    run.require(sorted(archive)==sites,'old sites')
    pilots,rows,distinct=ingest(path,sites)
    formal={arm:{r['site']:r for r in rows if r['arm']==arm} for arm in run.FORMAL}
    pairs=[pair(formal['base'][site],formal[brake.DEFAULT][site],archive[site]) for site in sites]
    summary=dict(simulation_only=True,closed_loop_scope='last active policy tick to prior release, exclusive',
        dt=.0005,policy_ms=20,quiet_bins=10,thresholds=dict(xy_m_s=run.calc.XY,omega_rad_s=run.calc.SPIN),
        pilot=list(run.PILOT),pilots=len(pilots),formal=len(rows),distinct=distinct,selected=brake.DEFAULT,
        pins=previous.PINS,baseline_sha=previous.sha(original),filter_sha=previous.sha(Path(brake.__file__)),
        formal_summary={k:summarize(v.values()) for k,v in formal.items()},
        delay_delta_ms=dict(sorted(Counter(r['later_ms'] for r in pairs).items())),
        increased_net=[r['site'] for r in pairs if r['delta_net_mm']>0],
        increased_confirmed=[r['site'] for r in pairs if r['delta_confirmed_mm']>0])
    out.mkdir()
    write(out/'先导.csv',pilots)
    write(out/'闭环.csv',rows)
    write(out/'环境.csv',pairs)
    (out/'摘要.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(f"{len(pairs)} paired sites, {len(pilots)} pilots, {len(rows)} formal rows, {distinct} distinct site × arm")


if __name__=='__main__':
    score(Path(sys.argv[1]),Path(sys.argv[2]))
