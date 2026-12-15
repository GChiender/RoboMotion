"""Offline navigation eligibility and mission evidence. Never grants a dispatch."""
from .run import MAIN,ALT,GROUPS,bank,require
from .agent import rows
from .predict import suggest
from .atlas import choose
from s2r_scenecam.agent import accepted
import json

def summary():
    values={p:{g:{r['site']:r for r in rows(p,g)[0]} for g in GROUPS} for p in (MAIN,ALT)}
    b=bank()
    units=[]
    for s,m in b['maps'].items():
        prop=suggest(m,b['closures'][s])
        require(prop==b['proposals'][s],'proposal')
        decision=prop['action']
        events=[]
        for g in GROUPS:
            original=values[MAIN][g][s]
            r=choose(decision,original,values[ALT][g].get(s))
            events.append(dict(scenario=g,baseline=accepted(original),passed=r is not None and accepted(r),
              reason=r['reason'] if r else prop['why'],trace=r['trace'] if r else None,original_trace=original['trace']))
        units.append(dict(site=s,name=m['label'],decision=decision,navigation_ok=all(v['passed'] for v in events),events=events))
    return dict(device=False,authorized=False,deployment='REVIEW',proposal='scripted',real_contacts=0,maps=units)

if __name__=='__main__':print(json.dumps(summary(),ensure_ascii=False,indent=2))
