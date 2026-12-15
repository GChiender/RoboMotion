"""Secondary check of extreme conditional velocity means on archived traces via HiGHS LP."""
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linprog
from s2r_refuge.wheel_envelope import envelope

out=Path(__file__).resolve().parent/'正式'
errors=[]
for path in sorted(out.glob('*.npz')):
    with np.load(path) as z:
        for given in (0,1):
            for slot in (0,1):
                b=z[f'x{given}_{slot}_balance']
                for j,x in enumerate(np.vstack([b[:1,4],b[:,5]]).T):
                    for n in (0,3,27,80,99):
                        t=z['t'][n]/1e6
                        lo,hi=envelope(x,t)[3:5]
                        times=np.arange(len(x))*.5
                        knots=np.r_[t-8,times[(times>t-8)&(times<t)],t]
                        values=np.interp(knots,times,x)
                        for sign,target in ((1.,lo),(-1.,hi)):
                            lp=linprog(values*sign,A_eq=np.vstack([np.ones_like(knots),t-knots]),
                                b_eq=[1.,.5],method='highs')
                            assert lp.success
                            errors.append(abs(lp.fun*sign-target))
print('scipy',scipy.__version__,'extrema',len(errors),'max_error_rad_s',max(errors))
assert len(errors)==1280 and max(errors)<1e-8
