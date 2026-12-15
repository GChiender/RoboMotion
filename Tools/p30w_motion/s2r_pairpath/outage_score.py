"""Recompute all clocks and actuation from the sealed arrays."""
from pathlib import Path
import sys,json
from s2r_camloop.boot_source import SETS
from s2r_newaisle.texture_run import require,write
from .outage import SITES,CASES
from .outage_audit import HERE,PRIMARY,clock_only,trial
from .outage_clock import START,table


def paired(site,data):
    subset={(r['profile'],r['extended']):r for r in data if r['site']==site}
    a=subset['edge10',0];b=subset['freeze',0]
    require(a['final']=='COMPLETED' and b['repeated_pairs']==20 and b['first_stop_phase']=='watch'
           and not b['first_stop_person'] and not b['first_stop_occupied'],'comparison')
    row=dict(site=site,provider=a['provider'],healthy_stop_ms=a['first_stop_ms'],
             freeze_stop_ms=b['first_stop_ms'],freeze_extra_ms=b['first_stop_ms']-a['first_stop_ms'],
             healthy_still_ms=a['still_ms'],freeze_still_ms=b['still_ms'],
             freeze_still_extra_ms=b['still_ms']-a['still_ms'],freeze_lead_ms=b['still_lead_ms'])
    for tag in START:
        x=subset[tag,int(tag in ('burst','both'))]
        for k in ('trip_ms','granted_immediately_before','permission_ended_ms','zero_command_ms',
                  'still_ms','stop_delay_ms','age_recovered_ms','observed_after_recovery_ms'):
            row[tag+'_'+k]=x[k]
    return row


def run(dest,root):
    rows=[];pins=[]
    for ext,tags in ((False,CASES),(True,('burst','both'))):
        for tag in tags:
            for site in SITES:
                row,hashes=trial(root,tag,site,ext)
                rows.append(row);pins.append(hashes)
    pairs=[paired(s,rows) for s in SITES]
    clocks=[clock_only(t) for t in START]
    raw=[r for t in START for r in table(t)]
    d={t:[x for x in rows if x['profile']==t and not x['extended']] for t in CASES}
    require(len(set(p['route'] for p in pins))==6 and len(rows)==48,'coverage')
    require(all(r['age_recovered_ms'] and r['full_crossing'] and not r['post_trip_grant']
            for r in rows if r['extended']),'follow-up')
    stats=dict(offline=True,device=False,independent_validation=False,sites=SITES,new_layouts=0,
         physical_trials=36,review_extensions=12,steps=sum(x['steps'] for x in rows),
         c2_metadata=SETS['C'][1],parent=PRIMARY,edge10_measured=False,ttl_ms=250,control_ms=20,
         missed_freezes=sum(x['trip_ms'] is None for x in d['freeze']),
         incidents=sum(len(d[t]) for t in START),releases_after_fault=sum(r['post_trip_grant'] or 0 for r in rows),
         healthy_exact=6,clock_replay=clocks)
    for tag in CASES:
        records=d[tag]
        moving=[x for x in records if x['granted_immediately_before']]
        stats[tag]=dict(trials=len(records),completed=sum(x['final']=='COMPLETED' for x in records),
              review=sum(x['final']=='REVIEW' for x in records),moving_on_trip=len(moving),
              max_brake_ms=max((x['brake_ms'] for x in moving),default=None),
              max_time_to_still_ms=max((x['stop_delay_ms'] for x in moving),default=None))
    from .outage_report import report
    dest.mkdir(parents=True)
    for name,items in [('闭环',rows),('配对',pairs),('来源',pins),('时钟',raw),('投递',clocks)]:
        write(dest/(name+'.csv'),items)
    (dest/'汇总.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    (dest/'报告.md').write_text(report(stats,pairs))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'试验')
