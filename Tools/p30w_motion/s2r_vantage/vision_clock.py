"""Re-time recorded paired results on the existing simulation clock."""
from s2r_async.schedule import Calendar, MS
from s2r_async.lease import STEP, TTL
from s2r_watch.order import OrderedGate

def check(condition,message):
    if not condition:raise ValueError(message)


def complete(arrival,service):
    times=[]
    prev=None
    for t,d in zip(arrival,service,strict=True):
        check(type(t) is int and type(d) is int and d>0 and (prev is None or t>prev),'service tape')
        times.append((max(t,times[-1]) if times else t)+d)
        prev=t
    return times


def slack(arrival,service,stamps,guard):
    done=complete(arrival,service)
    check(len(done)==len(stamps)==len(guard),'length')
    return [((s+TTL-g)//STEP)*STEP-t for s,g,t in zip(stamps[:-1],guard[:-1],done[1:],strict=True)]


def replay(arrival,service,stamps,guard,flags,lead=None,start=-600,stop=14000):
    c=Calendar()
    end=complete(arrival,service)
    gaps=slack(arrival,service,stamps,guard)
    for i,(s,t,g,pair) in enumerate(zip(stamps,end,guard,flags,strict=True)):
        early=[]
        if lead is not None:
            for delay,f in zip(lead[i],pair,strict=True):
                check(0<=delay<=service[i],'early timing')
                if f==1:early.append((t-service[i]+delay,True))
        c.add((i,s,t,g,pair,True),early)
    data=[]
    for t in range(start,stop,20):
        v=c.sample(t*MS)
        age=-1 if v['age'] is None else v['age']/MS
        data.append((t,-1 if v['serial'] is None else v['serial'],age,v['streak'],
                    int(v['new']),int(v['early']),int(v['valid']),int(bool(v['fault'])),v['fault'],int(v['alarm'])))
    return data,end,gaps


def opening(data,old,home):
    gate=OrderedGate(home)
    for t,seq,age,n,new,tip,ok,bad,fault,alarm in data:
        if t<0:continue
        row=old[t//20]
        check(row['t']==t and row['free'] and row['ok'] and row['healthy'],'opening differs')
        ready=gate.sample(t,xy=row['xy'],yaw=row['yaw'],still=row['still'],healthy=not bad,
                         range_ms=row['range_ms'],age_ms=age,serial=seq,free=bool(ok),
                         blocked=row['blocked'],ok=row['ok'])
        if gate.phase=='review':return None,t
        if ready:return t,None
        if t==3000:break
    return None,None
