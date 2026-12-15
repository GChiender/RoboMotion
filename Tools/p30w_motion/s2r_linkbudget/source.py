"""Conservative interval arithmetic for two recordings. Times are integer ns."""
def check(ok,why):
    if not ok:raise ValueError(why)

def lower(previous,dq,rx,ppm):
    """Elapsed board time before both host receives, allowing a bounded host speedup."""
    check(len(dq)==len(rx)==2 and all(type(x) is int for x in (previous,*dq,*rx,ppm))
          and min(dq)>previous>=0 and min(rx)>=0 and ppm>=0,'paired integer clocks')
    return max(t-previous+(max(rx)-h)*1_000_000//(1_000_000+ppm) for t,h in zip(dq,rx))

def paired(x,y):
    return len(x)==len(y)==3 and bool(x[0]) and x==y

def next_offsets(seq,t,dq):
    check(len(seq)==len(t)==len(dq) and all(a>=b for a,b in zip(dq,t)),'columns')
    check(all(b>a for col in (seq,t,dq) for a,b in zip(col,col[1:])),'chronology')
    return [dq[i]-t[i+1] for i in range(len(seq)-1) if seq[i+1]==seq[i]+1]

def payload(buf,pos,start,size):
    check(0<=pos==start and size>0 and start+size<=len(buf),'offset or truncated frame')
    return buf[start:start+size]

def mjpeg_modes(data):
    import json
    answer=[]
    cam=None
    include=False
    for line in data.splitlines():
        if line.startswith('/dev/'):
            cam=line.split()[0].split('/')[-1]
            include=False
        elif line.startswith('format '):
            include=line.split()[1]=='MJPG'
        elif include and line and line[0].isdigit():
            x,y,rates=line.split(maxsplit=2)
            answer.append((cam,int(x),int(y),json.loads(rates)))
    return answer

def rate(stamps,sizes):
    check(len(stamps)==len(sizes)>1 and min(sizes)>0 and
          all(b>a for a,b in zip(stamps,stamps[1:])),'sample interval')
    elapsed=stamps[-1]-stamps[0]
    return (len(stamps)-1)*1e9/elapsed,sum(sizes[1:])*8000/elapsed
