"""Trace the largest historical SIM-to-SIM squared-error change. No parameter changes."""
from pathlib import Path
import sys
import numpy as np
from .drive_run import c


def trace(out):
    root = out/'一致性'
    chosen = c.load(root/'冻结.json')['scores']['selected']
    rows = []
    details = []
    for item in c.read(root/'复验/轨迹.csv'):
        with np.load(root/'复验'/item['file']) as f:
            z = dict(f)
        v = c.base.errors(z, 'sim')[0]
        sel = list(z['models']).index(chosen)
        pair = [1, sel]
        mse = (v[:, pair, -1]**2).mean(-1)
        increase = mse[:,1]-mse[:,0]
        i = np.argmax(increase)
        other = np.sqrt((mse.sum(0)-mse[i])/(len(mse)-1))
        common = dict(segment=item['segment'], start_ns=z['start'][i])
        rows.append(dict(common, index=i, delta_sum=increase.sum(), delta_single=increase[i],
                         without_one_full=other[0], without_one_selected=other[1]))
        for j in range(10):
            for k, name in enumerate(z['axes'][12:]):
                driver = z['mit'][i,pair,2*j:2*j+2,12+k,1]
                details.append(dict(common, ms=20*(j+1), axis=name, feedback=z['truth'][i,j,12+k,1],
                                    full_error=v[i,1,j,k], selected_error=v[i,sel,j,k],
                                    first_target_diff=driver[1,0]-driver[0,0],
                                    second_target_diff=driver[1,1]-driver[0,1]))
    c.csv_out(out/'最差单窗.csv', rows)
    c.csv_out(out/'最差单窗逐轮轨迹.csv', details)


if __name__ == '__main__':
    trace(Path(sys.argv[1]))
