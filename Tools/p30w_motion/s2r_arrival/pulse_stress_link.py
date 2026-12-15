"""Verify the natural branch and exact end of the common segment in each prolonged stop."""
from pathlib import Path
import numpy as np,sys
from s2r_mission.branch import csv_out,require,m,read

def main(root,stress,source,out):
    records=m.load(source/'完成.json')
    trials={r['site']:r for r in records if r['model']=='sr9'}
    schedule={r['site']:r for r in read(source/'排程.csv') if r['model']=='sr9'}
    rows=[]
    for job,archive in [('pulse',stress/'fork'),('continuous',root/'fork2')]:
        for item in read(archive/'fork.csv'):
            site=item['site'];first=int(item['first']);start=int(item['start'])
            npz=archive/(site+'.npz')
            require(m.sha(npz)==item['file'],'fork')
            if job=='pulse':
                f,=source.rglob(site+'_sr9_flat_clean/trace.npz')
                require(first==int(schedule[site]['first']),'first')
                require(m.sha(f)==trials[site]['item']['entry']['row']['trace'],'archive')
            else:
                f=root/'early'/next(r['path']for r in read(root/'early.csv') if r['trace']==item['source'])
                require(m.sha(f)==item['source'],'trace')
            with np.load(f) as z,np.load(npz) as fork:
                cmd=z['command'];end=first+int(np.flatnonzero(abs(cmd[first:]).max(1)>1.e-10)[0])
                duration=end-start
                require(np.array_equal(fork['active_dry_pose'][1:duration+1],z['plant'][start:end,:13]),'plant')
                require(np.array_equal(fork['active_dry_mit'][1:duration+1],z['mit'][start:end]),'targets')
                require(not np.array_equal(fork['active_dry_mit'][duration+1],z['mit'][end]),'no divergence')
            r,=[x for x in read(stress/'watch/复核.csv') if (x['trial'],x['site'],x['case'],x['arm'])==(job,site,'dry','active')]
            t=int(r['fault_at']) if r['fault_at'] else None
            rows.append(dict(trial=job,site=site,trace=m.sha(f),start_ms=start*20,trigger_ms=first*20,
                             next_command_ms=end*20,checked_ticks=duration,
                             forced_alarm_ms=t,after_natural_ms=t-end*20 if t is not None else None))
    require(len(rows)==6,'all sites')
    csv_out(out,rows)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
