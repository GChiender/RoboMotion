"""Post-hoc section accounting. This is not a new fit or a held-out dynamics run."""
from s2r_async.clock_tools import *
import numpy as np
out=Path(sys.argv[1]);history=out.parent/'转向回环01'
old=read(signed(history,'长转对照.csv'))
marks=read(signed(history,'纯视觉长转.csv'))
clock=read(signed(out.parent/'图像交付核对01','逐对预算.csv'))
x={int(a['seq']):a for a in read(out/'D2双侧.csv')}
events=[]
for event in ('3','4'):
    a=next(u for u in old if u['event']==event)
    pair=[u for u in marks if u['event']==event]
    l,h=map(int,(pair[0]['first'],pair[0]['last']))
    assert all(int(u['first'])==l and int(u['last'])==h for u in pair)
    vals={k:float(x[h][k])-float(x[l][k])for k in list(x[l])[7:]}
    assert abs(vals['mean_flow']-float(a['vision_deg']))<1e-8
    events.append(dict(event=event,first=l,last=h,n=h-l+1,admitted=sum(int(x[k]['admitted']) for k in range(l,h+1)),
           start_ok=x[l]['admitted'],end_ok=x[h]['admitted'],**vals,old_sr9=float(a['sr9_deg']),old_selected=float(a['selected_deg'])))
write(out/'留出长段.csv',events)
print(events)
cases=[]
for g in ('D1','D2'):
    fixed=read(out/(g+'补偿.csv'))
    release=read(out/(g+'交付复验.csv'))
    for r in release:
        if r['camera']!='mean':continue
        i=int(r['seq'])
        a,b,c=map(lambda k:abs(float(r[k])),['transport','hold','constant'])
        cases.append(dict(group=g,seq=i,prior=r['current'],fault=r['fault'],future_score=r['ref_ok'],
            error=a,above1=int(a>1),worse_hold=int(a>b),worse_constant=int(a>c),
            alarm=clock[i]['alarm'],bad=clock[i]['bad'],fit_step=0))
write(out/'交付反例.csv',cases)
