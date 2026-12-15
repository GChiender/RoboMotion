"""Check uniqueness, exact step identity and the closed-endpoint sensitivity separately."""
from pathlib import Path
import sys
import numpy as np
from s2r_dispatch.collate import read,load,require,sha
from patrol30.mission import plan


def first(x):
    ix=np.flatnonzero(x)
    return int(ix[0]) if len(ix) else -1


def audit(root):
    sites=load(root/'全部地图.json')
    history=set()
    total=changed=cross=bad=after=exposures=losses=0
    for p in [root,root/'新图']:
        for rec in load(p/'运行.json'):
            folder=p/rec['surface']/rec['rule']/rec['folder']
            trace=folder/rec['name']/'trace.npz'
            require(sha(trace)==rec['npz'],'digest')
            history.add(rec['npz'])
            record=load(folder/rec['name']/'review.json')
            site=sites[rec['site']]
            tasks=plan(site)[1]
            require(rec['map_sha']==site['hash'] and len(tasks)==len(record['tasks'])
                  and all(list(x)==y for x,y in zip(tasks,record['tasks'])),'layout')
            with np.load(folder/'hold.npz') as a,np.load(trace) as z:
                q=np.vstack((z['warm'][-1],z['plant'][:,:13]))
                passed=(a['peak_xy'][160:]<=.01)&(a['peak_spin'][160:]<=.05)
                obs=z['observations']
                target=z['requested']
                cmd=z['command']
                if rec['case']=='gpt' and rec['attempts']:
                    at=next(e['ms']//20 for e in record['events'] if e['status']=='REVIEW')
                    require(not target[at:].any() and not obs[at:,17].any() and
                            (abs(cmd[at:at+9]).max(1)>1.e-10).all() and not cmd[at+9:].any(),'gpt delay')
                    losses+=1
                moving=abs(cmd).max(1)>1.e-10
                stops=np.flatnonzero(moving[:-1]&~moving[1:])+1
                for s in stops:
                    end=first(moving[s:])
                    end=len(cmd) if end<0 else s+end
                    total+=1
                    if end-s<25:continue
                    good=np.lib.stride_tricks.sliding_window_view(passed[s:end],25).all(1)
                    body=q[s:end-24]
                    closed=good&(np.hypot(body[:,7],body[:,8])<=.01)&(np.linalg.norm(body[:,10:13],axis=1)<=.05)
                    shifted=first(closed)
                    changed+=int(shifted!=first(good))
                    if shifted<0:continue
                    unsafe=np.flatnonzero(~passed[s+shifted+25:end])+s+shifted+25
                    if not len(unsafe):continue
                    require(not cmd[unsafe].any() and not target[unsafe].any(),'movement after first settle')
                    bad+=len(unsafe)
                    exposures+=int(obs[unsafe,17].sum())
                    cross+=1
                    after+=int(obs[unsafe,17].any())
    print('distinct physical files',len(history),'moving loss',losses,'zero intervals',total,'changed timestamps',changed,
          'recross',cross,'ticks',bad,'permitted intervals',after,'permitted ticks',exposures)
    require((len(history),losses,total,changed,cross,bad,after,exposures)==(226,22,2400,66,26,203,22,161),'recheck')


if __name__=='__main__':audit(Path(sys.argv[1]))
