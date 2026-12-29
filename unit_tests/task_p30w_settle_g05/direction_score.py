"""Count paired brake sensitivities. A pointwise best action is not an implementable policy."""
from measure import ROOT,tl,rows
import sys
from collections import defaultdict
import numpy as np

def statistics(path):
    cells=defaultdict(list)
    matches=defaultdict(dict)
    for kind in ('coupled','sensitivity'):
        for d in rows(path/(kind+'.csv')):
            a=int(d.get('multiplier','1'));mu=float(d['mu'])
            cells[a,mu].append(d)
            if a==1:
                key=(int(d['case']),d['mode'],d['window'])
                assert mu not in matches[key]
                matches[key][mu]=d
    assert len(cells)==5 and len(matches)==3000
    summary=[]
    policies=[]
    for (a,mu),data in sorted(cells.items()):
        assert len(data)==3000
        examples=defaultdict(list)
        for d in data:examples[int(d['case'])].append(d)
        assert len(examples)==200
        moved=crossings=reduced=0
        base=[];good=[]
        for k,group in sorted(examples.items()):
            assert len(group)==15 and len({(r['mode'],r['window'])for r in group})==15
            original,goal=[float(group[0][j])for j in ('reference','goal')]
            assert all(float(q['reference'])==original and float(q['goal'])==goal for q in group)
            e=abs(original-goal)
            err=min(abs(float(v[s+'_final'])-goal)for v in group for s in ('minus','plus'))
            moved+=int(err<e);crossings+=int(any(int(r['crossed'])for r in group))
            reduced+=int(err<=.5*e)
            base.append(e);good.append(min(e,err))
        summary.append(dict(multiplier=a,mu=mu,pairs=len(data),cases=len(base),crossings=crossings,any_reduction=moved,
            reduction_by_half=reduced,mae=np.mean(base),best_pointwise_with_zero_mae=np.mean(good),worst=max(base),
            failures=sum(int(d[s+'_'+k])for d in data for k in ('clips','limits','failed') for s in ('minus','plus'))))
    for key,group in matches.items():
        assert set(group)=={.5,.7,.9}
        rec=dict(case=key[0],mode=key[1],window=key[2])
        tones=[float(group[mu]['half'])for mu in sorted(group)]
        rec['same_half_sign']=int(min(tones)>0 or max(tones)<0)
        for sign in ('minus','plus'):
            gains=[]
            for mu,r in sorted(group.items()):
                x=float(r['goal'])
                gain=abs(float(r['reference'])-x)-abs(float(r[sign+'_final'])-x)
                rec[f'{sign}_mu{round(10*mu)}']=gain
                gains.append(gain)
            rec[f'{sign}_min']=min(gains)
        rec['same_sign_improves_all']=int(max(rec['minus_min'],rec['plus_min'])>0)
        policies.append(rec)
    return summary,policies

if __name__=='__main__':
    dst=ROOT/sys.argv[1]
    a,b=statistics(dst)
    tl.table(dst/'directions.csv',a)
    tl.table(dst/'across_mu.csv',b)
    for r in a:print(r['mu'],r['multiplier'],r['any_reduction'],r['reduction_by_half'],r['crossings'],r['mae'],r['best_pointwise_with_zero_mae'])
    print('sign',sum(r['same_half_sign']for r in b),'common',sum(r['same_sign_improves_all']for r in b),'cases',len({r['case']for r in b if r['same_sign_improves_all']}))
