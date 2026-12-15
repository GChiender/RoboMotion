from .guard import require
def protect(age,delay):
    require(all(type(x)==int and x>=0 for x in [age,delay]),'age and delay')
    return age+delay>=135000000

ORDER=[(2576,1),(7682,1),(7682,0),(2576,0),(7682,1),(2576,1)]
def decide(score):
    require([(s['start'],s['rule']) for s in score]==ORDER,'incomplete comparison')
    return all(s['changes']==s['crops']==0 and (not s['rule'] or s['late']==0) for s in score)

def summarize(i,rows,reference,hot):
    j,on=ORDER[i] if i<len(ORDER) else (-8,1)
    ms=1000000
    start=max(0,j+8)
    require(len(rows)==len(reference)==(8082 if j==-8 else 392),'input size')
    fields=['terminal0','terminal2','detail0','detail2']
    checks=[]
    prev=None
    last=-20*ms
    for k,(x,y) in enumerate(zip(rows,reference,strict=True)):
        seq=int(x['seq'])
        t={f:int(x[f+'_ns']) for f in 'age due begin submit decoded resume primary feature finish'.split()}
        require(seq==int(y['seq']) and int(x['order'])==k and int(x['index'])==k-8 and int(x['warm'])==(k<8) and
                t['due']<=t['submit']<=t['begin']<=t['decoded']<=t['resume']<=t['primary']<=t['feature']<=t['finish']
                and t['finish']-t['due']==int(x['due_latency_ns']),'event order')
        needed=prev is not None and prev['age']+(prev['resume']-prev['due'] if on else 0)>=(135 if on else 150)*ms
        require(int(x['gated'])==needed and (not needed or t['resume']>=prev['feature']),'dispatch')
        prior=prev
        prev=t
        if k+j<0:
            require(t['age']==0 and t['due']==int(y['due_ns']),'warmup')
            continue
        a=hot[j+k]
        rx=int(a['rx_ns'])
        require(t['age']==rx-int(a['previous_ns']) and rx-int(hot[start]['rx_ns'])==t['due']
              and seq==int(a['measure_seq']),'causality')
        completion=rx+t['finish']-t['due']
        last=max(completion,last+20*ms)
        diff=sum(x[f]!=y[f] for f in fields)
        cap=int(a['deadline_ns'])
        checks.append(dict(window=i,rule=on,seq=int(a['seq']),measure_seq=seq,scored=int(k>=8),
             gate=int(needed),delay=t['resume']-t['due'],age=t['age'],gpu_ns=t['feature']-t['resume'],
             latency_ns=completion-rx,slack_ns=cap-last,late=int(last>cap),changes=diff,
             crops=int(int(x['crops'])!=int(y['crops']))))
    active=[x for x in checks if x['scored']]
    return dict(window=i,rule=on,start=j,pairs=len(active),late=sum(x['late'] for x in active),
        slack=min(x['slack_ns'] for x in active),gated=sum(x['gate'] for x in active),
        changes=sum(x['changes'] for x in checks),crops=sum(x['crops'] for x in checks)),checks
