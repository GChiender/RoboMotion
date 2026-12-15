"""Pair both cameras, test shifts predicted only by the first intact pass, tie back to the prior output."""
from .history_score import PRIOR,require,read

def fixed_shift(seed,epoch):
    require((seed['first'],seed['last'],seed['pairs'],seed['epoch'])==(0,5300,5301,1)
            and type(epoch) is int and epoch in (2,3)
            and all(type(seed[k]) is int and seed[k]>=0 for k in ('new0','new2')),'invalid calibration cycle')
    return (seed['new0']+seed['new2'])*(epoch-1)

def join(a,b):
    keys=('seq','reference','jpeg','epoch','ref_epoch','method','section')
    require(a['camera']=='video0' and b['camera']=='video2' and all(a[k]==b[k] for k in keys),'incorrect view')
    x,y=a['different'],b['different']
    return dict(**{k:a[k] for k in keys},changed0=x,changed2=y,both=x*y,neither=(1-x)*(1-y),any=int(bool(x+y)),
                residual=max(a['after'],b['after']),posthoc_residual=max(a.get('posthoc',a['after']),b.get('posthoc',b['after'])))

def audit(checks,segments):
    packed=[]
    ref=read(PRIOR/'循环/小计.csv')
    for a,b in zip(checks[::2],checks[1::2],strict=True):
        item=join(a,b)
        if a['method']=='whole':
            require(a['ref_epoch']==1 and a['shift']==b['shift']==fixed_shift(segments[1],a['epoch']),'bad forecast')
        packed.append(item)
    summary=[]
    for tag,n in [('prefix',2773),('suffix',5382),('second',5301),('partial',2026)]:
        rows=[x for x in packed if x['section']==tag]
        require(len(rows)==len(set(r['seq'] for r in rows))==n,'row count')
        label=rows[0]['method']
        cycle=rows[0]['epoch']
        stats={k:sum(x[k] for x in rows) for k in ('changed0','changed2','both','neither','any','residual','posthoc_residual')}
        if label=='legacy':
            old,=[r for r in ref if r['segment']==tag]
            require(int(old['pairs'])==n==int(old['both_terminal']) and int(old['both_detail'])==stats['neither'] and
                int(old['detail0'])==stats['changed0'] and int(old['detail2'])==stats['changed2'],'prior pair identity')
        summary.append(dict(method=label,section=tag,pairs=n,seq_start=rows[0]['seq'],seq_end=rows[-1]['seq'],
                independent_history=0,predicted_shift=None if label=='legacy' else fixed_shift(segments[1],cycle),**stats))
    return summary
