"""Produce a deterministic audit package. No engine, equipment, network or writable original."""
from pathlib import Path
from collections import Counter
import csv,itertools,json,statistics,sys
from .lead_chain import chain,digest,record,need

SITES=tuple('N41'+str(i) for i in range(1,9))
ARMS=('match','deeper')
PHASES=('matched','later6','later12')
STAGES=('before_sample','in_transit','before_veto','same_tick','ramping','zero','stable_window','confirmed','clear')


def table(dest,rows):
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(rows):
    hit=[r for r in rows if r['hit_ms'] is not None]
    stages=Counter(r['hit_stage'] for r in rows)
    need(set(stages)<=set(STAGES),'unknown stage')
    return dict(n=len(rows),hits=len(hit),**{s:stages[s] for s in STAGES},
                onset_inside=sum(r['appearance_ms']==r['entry_ms'] for r in rows),
                deny_before_entry=sum(r['deny_ms']<r['entry_ms'] for r in rows),
                hit_on_appearance=sum(r['hit_after_start_ms']==0 for r in hit),
                hit_after_deny=sum(r['hit_after_arrival_ms']>0 for r in hit),
                hit_zero_cmd=sum(r['hit_after_zero_ms']>=0 for r in hit),
                hit_zero_above_1cm_s=sum(r['hit_after_zero_ms']>=0 and r['body_speed_hit_mps']>.01 for r in hit),
                pixel_hit=sum(r['pixel_ms'] is not None for r in rows),
                hit_by_raw=sum(r['hit_ms']<=r['range_raw_ms'] for r in hit),
                hit_by_any_cue=sum(r['hit_ms']<=r['arrival_ms'] and
                         (not r['cue_ns'] or r['hit_ms']*1e6<=r['cue_ns']) for r in hit),
                hit_after_pixel=sum((r['hit_after_pixel_ms'] or 0)>0 for r in hit),
                hit_after_cue=sum((r['hit_after_cue_ms'] or 0)>0 for r in hit),
                hit_after_pair=sum(r['pair_ns'] is not None and r['hit_ms']*1e6>r['pair_ns'] for r in hit),
                hit_no_pixel=sum(r['pixel_ms'] is None for r in hit),
                onset_conflict=sum(r['freeze_onset_mm']<=0 for r in rows),
                deny_conflict=sum(r['freeze_deny_mm']<=0 for r in rows),
                hit_onset_conflict=sum(r['freeze_onset_mm']<=0 for r in hit),
                hit_deny_conflict=sum(r['freeze_deny_mm']<=0 for r in hit))


def distributions(rows):
    result={}
    for name in ('appearance_to_entry_ms','appearance_to_sample_ms','range_transit_ms','arrival_to_deny_ms',
                 'appearance_to_deny_ms','deny_to_zero_ms','zero_to_stable_ms','deny_to_stable_ms',
                 'appearance_to_stable_ms','entry_shortfall_ms','deny_shift_ms','deny_entry_lead_ms','hit_after_start_ms',
                 'hit_after_arrival_ms','hit_after_zero_ms','hit_after_stable_ms','hit_after_cue_ms',
                 'appearance_to_pixel_ms','pixel_to_cue_ms','pixel_to_pair_ms','prior_offset_ms',
                 'body_speed_deny_mps','body_speed_hit_mps','body_speed_zero_mps',
                 'displacement_deny_zero_mm','displacement_zero_stable_mm'):
        obs=[r[name] for r in rows if r[name] is not None]
        if obs:
            result[name]=dict(n=len(obs),lo=min(obs),median=statistics.median(obs),hi=max(obs))
    return result


def collect(root):
    path=root/'对时/任务.csv'
    with path.open(encoding='utf-8-sig',newline='') as f: tasks=list(csv.DictReader(f))
    need(sorted((r['site'],r['branch'],r['kind']) for r in tasks)==
         sorted(itertools.product(SITES,ARMS,PHASES)),'48 task keys')
    need(len(set(r['trace'] for r in tasks))==48,'duplicate trace')
    cfg={b:record(root/b/'设计.json') for b in ARMS}
    results=[]
    segments=[]
    for row in tasks:
        k,s,b=row['kind'],row['site'],row['branch']
        c=cfg[b]['conditions'][k][s]
        need(row['request_ms']=='3000' and row['first_ms']=='3000' and row['horizon_ms']=='14000'
             and row['holds']==row['restarts']=='1' and row['episodes']=='2','experiment')
        need(c==cfg['match']['conditions'][k][s] and
             c['start']==cfg[b]['conditions']['matched'][s]['start']+600*PHASES.index(k),'timing')
        item,passes=chain(root,row,c)
        results.append(item)
        segments.extend(passes)
    grouped=[dict(branch=b,kind=k,**group([r for r in results if r['branch']==b and r['kind']==k]))
             for b,k in itertools.product(ARMS,PHASES)]
    data=dict(task_sha256=digest(path),design_sha256={b:digest(root/b/'设计.json') for b in ARMS},
              counts=group(results),intervals=distributions(results),
              by_pass=[dict(pass_no=j,hits=sum(s['hit_ms'] is not None for s in segments if s['pass_no']==j),
                            still_before_hit=sum(s['still500_at_hit']==1 for s in segments if s['pass_no']==j),
                            confirmed_before_hit=sum(s['hit_stage']=='confirmed' for s in segments if s['pass_no']==j))
                       for j in (1,2)],by_camera={cam:{k:sum(r[cam+'_'+k] for r in results)
                       for k in ('live','depth_clipped','outside','small','hits')} for cam in ('front','rear')},
              no_marker=[dict(site=r['site'],kind=r['kind'],branch=r['branch'],
                              reason='depth' if r['front_depth_clipped']==r['front_live'] else 'mixed')
                         for r in results if r['pixel_ms'] is None],
              exceptions=[{k:r[k] for k in ('site','kind','branch','freeze_onset_mm','freeze_deny_mm','gap_mm')}
                          for r in results if r['hit_ms'] is not None and r['freeze_onset_mm']>0])
    return results,segments,grouped,data


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    rows,seg,groups,data=collect(root)
    out.mkdir()
    for key,items in [('事件链',rows),('横穿',seg),('分组',groups)]:
        table(out/(key+'.csv'),items)
    with (out/'统计.json').open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    from .lead_notes import explain
    with (out/'可见提前量.md').open('x') as f:f.write(explain(data,groups))
    print(json.dumps(data['counts'],ensure_ascii=False))
