from pathlib import Path
from math import sqrt
from csv import DictReader
root=Path(__file__).parent/'正式'
def take(tbl,**criteria):
    with (root/(tbl+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in DictReader(f) if all(r[k]==str(v) for k,v in criteria.items())]
def rms(rr,key):
    return '—' if not rr or not all(r[key] for r in rr) else round(sqrt(sum(float(r[key])**2 for r in rr)/len(rr)),6)
def count(rr,key):return sum(int(r[key]) for r in rr)
if __name__=='__main__':
 for side in ('measured','sim'):
    crit=dict(side=side,phase='run',kind='lateral')
    s=take('支撑',**crit)
    print(side,'n',*[count(s,k) for k in ['n','low_one','low_pair','screened']])
    if side=='sim':
        print([count(s,k) for k in ['multi_support','tp','fp','fn']])
    for meth in ['mid','low','two','pair','screened','wheel','no_leg','no_gyro','fd_two','leveled_low','loaded']:
        a=take('速度',**crit,method=meth)
        if not a:continue
        print(side,meth,'speed',rms(a,'sr9_gap_xy'),end=' ')
        for dur in (40,120,240):
            r=take('增量',**crit,duration_ms=dur,tail=0,method=meth)
            print(dur,count(r,'valid'),rms(r,'gap_xy'),rms(r,'gap_zero'),end=' ')
        print()
    for r in take('速度',**crit,method='pair'):
        print('pair_gap',r['clip'],*[round(float(r[k]),5) for k in ['est_x','est_y','sr9_x','sr9_y','sr9_gap_xy']])
 for meth in ['pair','low','two']:
    for mode in ('imu','cap','held'):
        for level in (0,1):
            r=take('时序',method=meth,kind='lateral',mode=mode,level=level)
            print(meth,mode,level,max(float(x['max_lag_ms']) for x in r),count(r,'low_pair'),count(r,'screened'),rms(r,'speed_rms'),rms(r,'delta_rms'))
 for r in take('增量',method='mid',phase='run',side='measured',duration_ms='120',tail=0):
    print(r['clip'],r['valid'],float(r['gap_xy']),float(r['gap_zero']))
