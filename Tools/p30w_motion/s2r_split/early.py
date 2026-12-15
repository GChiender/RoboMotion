"""Offline headroom only. No early commit or change to scheduling or data."""
from pathlib import Path
from collections import Counter
import sys
from .clock import CALL,MS,TTL
from .guard import require,read,save,HERE

def window(front,rear,at,adjusted,prior):
    require(all(type(x)==int and x>=0 for x in (front,rear,at,adjusted,prior)),'invalid pair clock')
    if max(front,rear)!=at or adjusted!=at:return 0,0
    first=min(front,rear)
    return at-first,max(0,at-max(first,prior))

def needed(previous,commit):
    end=previous+TTL
    limits=[(end-j*MS)//CALL*CALL+j*MS for j in range(20)]
    return max(0,commit-limits[0]),max(0,commit-min(limits))

def run(root,arr,dest):
    pair=read(HERE.parent/'link/正式/拆分15Hz.csv')
    alt=read(arr/'逐对.csv')
    times=[x for x in read(root/'交接.csv') if x['source']=='new']
    states=[];prior=0
    for t,p,a in zip(times,pair,alt,strict=True):
        seq=int(p['seq'])
        at=int(t['rx_ns'])
        require(p['seq']==t['seq']==a['seq'] and a['old']==p['old']==t['rx_ns'] and
            p['d_seq']==a['source']==t['transfer_seq'] and int(p['rf'])>=int(p['qf']) and
            int(p['rr'])>=int(p['qr']),'unbound pair')
        lead,after=window(int(p['rf']),int(p['rr']),at,int(a['adjusted']),prior)
        prior=int(t['commit_ns'])
        need,full=needed(int(t['previous_ns']),prior)
        require(need==max(0,-int(t['slack_ns'])) and (full>0)==bool(int(t['phases_late'])),'phase')
        states.append(dict(seq=seq,source=int(p['d_seq']),conflict=int(int(p['join'])!=at),
            floor_changed=int(int(a['adjusted'])!=at),coverage=int(a['sides']),
            lead_ns=lead,idle_ns=after,prev_idle_ns=states[-1]['idle_ns'] if states else 0,
            handoff_ns=int(t['handoff_ns']),need_ns=need,need20_ns=full,
            phase_count=int(t['phases_late'])))
    require(len(states)==8074,'length')
    dest.mkdir()
    save(dest/'逐对.csv',states)
    save(dest/'敏感.csv',[s for s in states if s['phase_count']])
    print({k:sum(s[k] for s in states) for k in ('conflict','floor_changed','phase_count')})
    print(Counter(x['coverage'] for x in states if x['lead_ns']))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
