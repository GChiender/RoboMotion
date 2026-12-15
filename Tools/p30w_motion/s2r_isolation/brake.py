"""Pre-set grid and observable-only selection, for simulation."""
import numpy as np
GRID={f'J{j:02}_g{g:03}':(j*.001,g*.01) for j in (0,3,10) for g in (100,85,70,55)}
BASE='J00_g100'
METRICS=('leg','wheel','gyro','tilt_deg','yaw_deg')
def hold(z):
    if z.shape!=(4,6) or not np.isfinite(z).all():raise ValueError('MIT')
    return bool(not z[:,1].any() and not z[:,3].any() and (z[:,4]==5.).all())

def screen(base,new):
    return bool(new['peak']<=15 and all(new[k]<=1.1*base[k] for k in METRICS))

def choose(rows):
    keys={'arm','peak','d7','d8',*METRICS}
    if any(set(row)!=keys for row in rows):raise ValueError('selection fields')
    db={r['arm']:r for r in rows}
    if len(rows)!=len(db) or set(db)!=set(GRID):raise ValueError('incomplete group')
    table=[]
    for k,(j,g) in GRID.items():
        row=db[k]
        if not np.isfinite([row[t] for t in keys-{'arm'}]).all() or min(row[t] for t in (*METRICS,'peak'))<0:
            raise ValueError('non-finite or invalid metrics')
        a,b=abs(row['d7']),abs(row['d8'])
        table.append(dict(**row,rotor=j,gain=g,admit=screen(db[BASE],row),mae=.5*(a+b),worst=max(a,b)))
    best=min((r for r in table if r['arm']!=BASE),key=lambda r:(not r['admit'],r['mae'],r['worst'],r['rotor'],-r['gain']))
    return best['arm'],table
