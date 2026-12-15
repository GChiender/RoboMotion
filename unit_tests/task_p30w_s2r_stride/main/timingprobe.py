from s2r_response import clocks,repeat
from s2r_pivot.free import *
from s2r_prefix import past
from s2r_sweep.clock_math import switches
phase.WORK=base.policy_clock.WORK=Path(__file__).parent
for k,raw,a,e in source(CHECK):
 t=a['t'][0];tt=raw['raw_target_send_ns'];aa,bb=switches(raw['raw_target'])
 print('modes',[(tt[xx]-t)/1e6 for xx in (aa,bb)])
 ix=tt.searchsorted(t-3000*MS)
 print((tt[ix-3:ix+6]-t)/MS,raw['raw_target'][ix-3:ix+6,0,6])
 for off in (0,100,1710,1810,2010,2210,2410,2610):
    start=t-off*MS
    try:
        p=prior.inputs('D1',raw,dict(a,t=[start]))
        print(off,'seed',p['wheels'].round(3),p['vel'][12:],p['anchor'],np.max(abs(p['predicted']-p['targets'][:,:12,0])))
    except Exception as err:print(off,'error',str(err))
    ids=tt.searchsorted([start-300*MS,start])
    print('delta',((tt[ids[0]:ids[1]:10]-start)/MS).round(2))
    try:
        sel=clocks.choose(clocks.prefix(k,raw,start))
        print(sel)
    except Exception as err:print('Prefix',err)
