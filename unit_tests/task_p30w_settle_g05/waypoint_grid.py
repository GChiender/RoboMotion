"""Reproduce the two requested angles and gap with the bounded planner; no raw playback."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys,math
from measure import ROOT,tl
from review import key,SAME_KEY,RAW_KEY,check,check_case,check_raw,close,finite
from bilateral import grid_for
from settled_eval import consecutive

def keys(name):
    if name=='phases':
        return list(product(['waypoint'],[.5,.7,.9],[-1.3,1.3],range(150,174),range(1,46),[150]))
    if name in ('distinct','unused'):
        return [('waypoint',mu,r,n,g,m)for sh,mu,r,n,g,sign,m in grid_for(name)]
    raise KeyError(name)

def validate(r):
    check(r['style']=='waypoint' and int(r['zero_ticks'])==200,'wrong planner')
    check_case(r)
    a,b,c=finite(r,'first_s first_error pause_deg')
    check(a>=.02*float(r['n']) and abs(b)<=2,'first waypoint')

def pair(r,v):
    validate(r)
    check_raw(v,expected='Sensed')
    check(key(v,RAW_KEY)==('step',*key(r,SAME_KEY)[1:]),'wrong matched replay')
    close(float(r['target']),float(v['target']),'angle target')
    return dict(zip(SAME_KEY.split(),key(r,SAME_KEY),strict=True))|dict(
        first_deg=math.degrees(float(r['r'])*.02*int(r['n'])),last_deg=r['target'],first_error_deg=r['first_error'],
        raw_request_s=.02*(int(r['n'])+int(r['m'])),planned_request_s=float(r['first_s'])+float(r['active_s']),
        raw_error_deg=v['error'],planned_error_deg=r['error'],planned_short_deg=r['short_error'],
        raw_xy_m=v['peak_xy'],planned_xy_m=r['max_xy'],
        raw_rate=max(finite(v,'cycle_wz cycle_psi_dot')),planned_rate=max(finite(r,'cycle_wz cycle_psi_dot')),
        raw_rl_n=v['cycle_rl_n'],planned_rl_n=r['cycle_rl_n'],
        raw_rl20_n=v['cycle_rl_20n'],planned_rl20_n=r['cycle_rl_20n'],
        raw_all_n=v['cycle_all_n'],planned_all_n=r['cycle_all_n'])

def evaluate(k):
    r=consecutive(k)
    try:validate({n:str(v) for n,v in r.items()})
    except (ValueError,KeyError)as e:
        r.update(problem=str(e),failed=1)
    else:r.update(problem='',failed=0)
    return r

def run(folder,workers,blocks):
    folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(workers)as pool:
        for name in blocks:
            cases=keys(name)
            # One immutable file per 360 runs, including all failures.
            for index in range(0,len(cases),360):
                data=list(pool.map(evaluate,cases[index:index+360]))
                full=[r for r in data if not r['failed']]
                print(name,index,len(data),len(full),[max(abs(r[n])for r in full) for n in ('error','short_error','cycle_wz','cycle_rl_n')]if full else '',flush=True)
                tl.table(folder/f'{name}_{index:04d}.csv',sorted(data,key=lambda r:-len(r)))

if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:])
