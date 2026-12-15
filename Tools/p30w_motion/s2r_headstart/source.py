from s2r_split.guard import HERE as PRIOR,sha,read,save,require
HERE=PRIOR.parents[1]/'task_p30w_s2r_headstart/main'
PIN='e707942e7abcb905d2ee89d1db466a9cdc2c1aebcc41707ae0b02f0976472789'
def release(base,queue,arrival,floors):
    require(len(queue)==len(arrival)==len(floors)==2 and
        all(type(n)==int and n>=0 for n in [base,*queue,*arrival,*(f for f in floors if f is not None)])
        and all(a>=q for a,q in zip(arrival,queue)),'invalid arrival')
    rx=[max(a,q+(b or 0)) for a,q,b in zip(arrival,queue,floors)]
    pad=max(0,base-max(rx))
    return tuple(v+pad for v in rx)
WINDOWS=[(2576,0),(2576,1),(6736,1),(6736,0),(7682,0),(7682,1)]
def inputs():
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN,'parent')
    from s2r_split.pins import FRESH
    link=PRIOR.parent/'link/正式'
    fs=[link/'D双摄.csv',link/'拆分15Hz.csv',PRIOR/'到达/逐对.csv',PRIOR/'实测/整场.csv']
    for f,d in zip(fs,['50a2054771ad3f38a2503ac442f96ced9cff9e5aa1af4003aeb28e8ca928783e',
          '7175343d01d75cd8dc6c3ea7a8ae98789c977357f24e1fe33af826529a8d8ca9',
          '57c180c79d120c63e5f3f61295be09df8e6975a923c78d47c821ab2f4f4fd8b7',FRESH],strict=True):
        require(sha(f)==d,'source')
    real,pairs,advanced,old=map(read,fs)
    ref=int(pairs[0]['old'])
    events=[(int(r['due_ns']),)*2 for r in old[:8]]
    for n,(p,v,r) in enumerate(zip(pairs,advanced,old[8:],strict=True)):
        s=real[int(p['d_seq'])]
        require(v['seq']==p['seq']==str(n+7) and v['source']==p['d_seq']==s['seq'] and
            int(r['seq'])==(4473+n)%5301 and int(p['old'])-ref==int(r['due_ns']),'binding')
        times=release(int(p['old']),[int(p[k]) for k in ('qr','qf')],[int(p[k]) for k in ('rr','rf')],
               [int(s[k]) if s[k] else None for k in ('rear_lb','front_lb')])
        require(max(times)==int(v['adjusted']) and max(events[-1])+ref<min(times),'clock')
        events.append(tuple(t-ref for t in times))
    require(len(events)==8082,'count')
    return old,events

def block(old,events,j,on):
    sl=slice(j+8,j+400) if j>=0 else slice(None)
    base=old[sl]
    ref=int(base[8]['due_ns'])
    targets=[int(x['due_ns'])-ref for x in base]
    clocks=[tuple((v if on else max(pair))-ref for v in pair) for pair in events[sl]]
    require(all(a<=max(b) for a,b in zip(targets,clocks,strict=True)),'early pair')
    return base,targets,clocks
