"""Offline evidence only. A simulated completion cannot enable any device."""
from pathlib import Path
import sys,math
from s2r_mission.branch import csv_out,read
from .missions import FAMILIAR,EXTRA,run,require


def classify(r):
    issues=[]
    if r['reason']!='complete' or int(r['strict'])!=1:issues.append('mission')
    if int(r['truncated']):issues.append('truncated')
    if int(r['target']):
        if not (r['gap_mm'] is not None and r['gap_mm']!='' and math.isfinite(float(r['gap_mm']))
                and float(r['gap_mm'])>0):issues.append('geometry')
        if not int(r['still500']):issues.append('entry')
    if float(r['overlap_ms'])!=0:issues.append('execution')
    if float(r['high_ms'])!=0:issues.append('graph')
    if int(r['passed'])!=1 and not issues:issues.append('other')
    return issues


def summary(root,out):
    seen={}
    for source,n in [('核验',144),('对时',48)]:
        rows=read(root/source/'任务.csv')
        require(len(rows)==n,'matrix')
        for r in rows:
            key=r['site'],r['kind'],r['branch']
            require(key not in seen and r['site'] in run.SITES,'key')
            codes=classify(r)
            seen[key]=dict(site=r['site'],kind=r['kind'],branch=r['branch'],provider=r['provider'],
                   target=int(r['target']),completed=int(r['strict']),execution_check=int(r['passed']),
                   joint_check=int(not codes),reasons='|'.join(codes) or 'none',trace=r['trace'])
    summary=[]
    for s in run.SITES:
        main=[seen[s,k,'watch'] for k in FAMILIAR+EXTRA]
        stress=[seen[s,k,'match'] for k in ('matched','later6','later12')]
        current=main+stress
        issues=sum(1-r['joint_check'] for r in current)
        reasons=sorted({v for r in current for v in r['reasons'].split('|') if v!='none'})
        summary.append(dict(site=s,provider=main[0]['provider'],cases=len(current),
                 completed=sum(r['completed'] for r in current),execution_check=sum(r['execution_check'] for r in current),
                 joint_check=len(current)-issues,review=issues,reason='|'.join(reasons) or 'none',
                 simulation_status='REVIEW' if issues else 'NEXT_OFFLINE_TEST',device_enabled=0))
    csv_out(out/'调度复核.csv',list(seen.values()))
    csv_out(out/'路线判定.csv',summary)
    print('离线巡检',len(seen),'组记录，待复核路线',sum(r['review']>0 for r in summary))


if __name__=='__main__':summary(*map(Path,sys.argv[1:]))
