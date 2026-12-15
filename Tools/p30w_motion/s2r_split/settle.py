"""Pre-specified SR9 historical warmup comparison."""
import math
from statistics import mean
from s2r_isolation.factor import require

GRID=(0,40,80,120,160,240,320,400)
BASE=120
TRAIN=('C4','C5','C9','C10','C12','C14','C15','C17','C18')
TEST=('D7','D8','D9','D10')
ABORT=TRAIN[5:]
METRICS=('abs_deg','leg','wheel','tilt','gyro')


def summarize(rows,keys):
    require(tuple(keys)==TEST or (bool(keys) and set(keys)<=set(TRAIN)),'cohort')
    session=keys[0][0]
    pairs={(x['key'],x['lead']) for x in rows}
    require(len(pairs)==len(rows) and pairs=={(s,t) for s in keys for t in GRID},'missing group')
    for x in rows:
        require(x['session']==session and x['sign_match'] in (0,1) and
                all(math.isfinite(x[k]) and x[k]>=0 for k in (*METRICS,'peak_tilt')),'invalid metric')
    table=[]
    for t in GRID:
        part=[x for x in rows if x['lead']==t]
        av={k:mean(float(x[k]) for x in part) for k in METRICS}
        table.append(dict(session=session,lead=t,count=len(part),signs=sum(x['sign_match'] for x in part),
                          peak=max(float(x['peak_tilt']) for x in part),worst=max(float(x['abs_deg']) for x in part),**av))
    baseline=table[GRID.index(BASE)]
    require(min(baseline[k] for k in METRICS)>0,'empty reference')
    for x in table:
        ratios=[x[k]/baseline[k] for k in METRICS]
        x.update(score=mean(ratios),worst_ratio=max(ratios),
                 admitted=max(ratios)<=1.1 and x['peak']<=15 and x['signs']>=baseline['signs'])
    return table


def choose(rows,omit=()):
    require(set(omit)<=set(TRAIN) and (len(omit)<=1 or tuple(omit)==ABORT),'sensitivity')
    table=summarize(rows,tuple(k for k in TRAIN if k not in omit))
    best=min((x for x in table if x['lead'] not in (0,BASE)),
             key=lambda x:(not x['admitted'],x['score'],x['worst_ratio'],x['worst'],x['lead']))
    return best['lead'],table


def locate(it,jt,at,lead,imu_limit,state_limit):
    import numpy as np
    from s2r_isolation.state import before
    require(lead>=0,'negative lead')
    i=before(np.asarray(it),at-lead,imu_limit)
    return i,before(np.asarray(jt),it[i],state_limit)


def decision(chosen,baseline,candidate,ratios):
    require(len(ratios)==16 and all(math.isfinite(x) and x>=0 for x in ratios),'axis ratios')
    require(chosen['session']=='C' and baseline['session']==candidate['session']=='D' and
            baseline['lead']==BASE and chosen['lead']==candidate['lead'] and
            candidate['lead'] in GRID and candidate['lead'] not in (0,BASE),'changed selection')
    gates=dict(admit=chosen['admitted'],score=chosen['score']<1.,
               signs=candidate['signs']>=baseline['signs'],worst=candidate['worst']<=baseline['worst'],
               peak=candidate['peak']<=15.,axis=max(ratios)<=1.1,
               **{k:candidate[k]<baseline[k] for k in METRICS})
    return dict(accept=all(gates.values()),gates=gates)
