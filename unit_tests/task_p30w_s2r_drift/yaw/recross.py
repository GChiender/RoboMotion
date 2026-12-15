"""Reopen 20ms control frames for every repeated violation and inspect the release boundary."""
import sys
from pathlib import Path
import numpy as np
from s2r_dispatch.collate import load,read,csv_out,require


def check(src,out):
    checks=[]
    winner=load(out/'迁移冻结.json')['candidate']
    catalog={(p.name,v['site'],v['surface'],v['model'],v['case']):(p,v)
       for p in (src,src/'新图',out/winner,out/'迁移') for v in load(p/'运行.json') if v['rule']=='ramp'}
    for r in read(out/'切换.csv'):
        if r['rebound']!='1':continue
        site,tag,model,case,arm=[r[k] for k in ('site','surface','model','case','arm')]
        key=('新图' if site>='P85' else src.name) if arm=='prior' else (
              winner if site=='P84' and tag=='D' and case=='normal' else '迁移')
        root,rec=catalog[(key,site,tag,model,case)]
        base=root/tag/'ramp'/rec['folder']
        a=(int(r['at_ms'])+int(r['confirm_inclusive_ms']))//20
        b=int(r['end_ms'])//20
        with np.load(base/'hold.npz') as h,np.load(base/rec['name']/'trace.npz') as z:
            speed=h['peak_xy'][160:];omega=h['peak_spin'][160:]
            ix=np.flatnonzero((speed[a:b]>.01)|(omega[a:b]>.05))+a
            obs=z['observations']
            require(len(ix)==int(r['bad_frames']) and not z['requested'][ix].any() and
                 not z['command'][ix].any(),'motion')
            recs=load(base/rec['name']/'review.json')['events']
            event=next(e for e in recs if e['ms']>=int(a)*20 and (
                e['status'] in ('STEP_DONE','COMPLETED') or 'RESUME' in e['effects']))
            resumes='RESUME' in event['effects']
            gap=event['ms']-(ix[-1]+1)*20
            require(gap>=(2500 if resumes else 500),'handoff')
            checks.append(dict(site=site,surface=tag,model=model,case=case,arm=arm,first_ms=a*20,
             from_ms=ix[0]*20,to_ms=(ix[-1]+1)*20,peak_mm_s=speed[ix].max()*1000,peak_rad_s=omega[ix].max(),
             lost_again=len(ix),next_observed_stop=obs[ix+1,6].sum(),permitted=obs[ix,17].sum(),
             requested_nonzero=np.any(z['requested'][ix]),command_nonzero=np.any(z['command'][ix]),
             event='RESUME' if resumes else event['status'],event_ms=event['ms'],gap_ms=gap))
    csv_out(out/'再超限.csv',checks)
    print('recrossings',len(checks),'next positive',sum(v['next_observed_stop'] for v in checks))


if __name__=='__main__':check(*map(Path,sys.argv[1:]))
