"""Timestamp join. Adjacent sensor intervals and host receipt stalls remain separate."""
from decimal import Decimal
from math import isfinite
from pathlib import Path
import sys
from s2r_pairpath.atlas import read,require,digest
from s2r_camloop.report import save

def intersects(a,b,c,d):
    if a>=b or c>=d:raise ValueError('empty or reversed interval')
    return a<d and b>c

def screen(lo,hi,gap):
    if not (isfinite(lo) and isfinite(hi) and lo<=hi):raise ValueError('invalid uncertainty')
    if gap:return 'gap'
    if -4<=lo and hi<=4:return 'within'
    if lo>4 or hi< -4:return 'outside'
    return 'uncertain'

def join(root,dest):
    reference=root/'periodic/正式'
    motion=root/'motion/正式'
    events={k:read(reference,name) for k,name in [('board','事件'),('rx','收包间隔')]}
    epochs=read(reference,'各段')
    windows=[]
    rows=[]
    def cover(key,segment,a,b):
        candidates={k for k in set(r['span'] for r in epochs) if
            sum(r['span']==k and int(r['first_ns'])<=a and int(r['last_ns'])>=b for r in epochs)==3}
        require(len(candidates)==1 and ('D1' if key=='D1' else 'C1') in candidates,'wrong session')
        span=candidates.pop()
        details=dict(span=span,key=key,segment=segment,first_ns=a,last_ns=b,duration_ms=(b-a)*1e-6)
        for name,records in events.items():
            for ch in ('imu','state','target'):
                group=[r for r in records if r['span']==span and r['channel']==ch]
                hits=[r for r in group if intersects(a,b,int(r['previous_board']),int(r['board']))]
                details[name+'_'+ch]=len(hits)
                for r in hits:
                    rows.append(dict(key=key,segment=segment,kind=name,span=span,channel=ch,order=r['order'],
                        previous_board=r['previous_board'],board=r['board'],board_gap=r['board_gap'],host_gap=r['host_gap']))
                if name=='board':
                    details['closest_'+ch+'_ms']=min((max(int(r['previous_board'])-b,a-int(r['board']),0) for r in group),default=-1)/1e6
        details.update(low_ms='',high_ms='',delay_ms='',simulation_ms='',screen4='')
        windows.append(details)
        return details
    for r in read(motion,'运行'):
        if r['direction']=='y' and int(r['mm'])==0:
            a=int(r['start'])
            cover(r['key'],'run',a,a+int(r['steps'])*500000)
    for r in read(motion,'边沿'):
        if r['direction']=='y' and int(r['mm'])==0:
            a=int(r['cmd_ns'])
            b=a+int(Decimal(r['board_confirmed'])*1_000_000)
            d=cover(r['key'],r['clip']+'_'+r['edge'],a,b)
            lo,hi=map(float,(r['low_ms'],r['high_ms']))
            d.update(low_ms=lo,high_ms=hi,delay_ms=r['board_first'],simulation_ms=r['sim_first'],
                screen4=screen(lo,hi,sum(d['board_'+k] for k in ('imu','state','target'))))
    require(len(set((r['key'],r['segment']) for r in windows))==len(windows),'duplicate')
    dest.mkdir()
    save(dest,'动作时钟',windows)
    if rows:save(dest,'异常索引',rows)
    print('covered',len(windows),'links',len(rows))
    for x in windows:
        if x['segment']=='run' or x['span']=='D1':
            print(x['key'],x['segment'],*[x[k+'_'+q] for k in ('board','rx') for q in ('imu','state','target')],x['screen4'])
if __name__=='__main__':join(*map(Path,sys.argv[1:]))
