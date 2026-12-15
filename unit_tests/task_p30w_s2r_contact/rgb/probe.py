"""Read-only characterization of existing graph timing and image dependency."""
import os,sys,time
from collections import Counter,defaultdict
def reject(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline')
sys.addaudithook(reject)
from s2r_rgb import fresh
pairs,_=fresh.verified()
sys.path.insert(0,str(fresh.V))
from policy10 import Patrol10
from overlap9 import overlap,build,cv2,torch
from source import read
import numpy as np
torch.set_num_threads(1); cv2.setNumThreads(1)
warm=[[read(c,60,idx) for c in ('video0','video2')] for idx in range(67,75)]
net=overlap(build(),warm[:2])
def profile(m):
    from torch.fx import Interpreter
    class Timed(Interpreter):
        def run_node(self,n):
            y=super().run_node(n)
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            self.where.append((n,e))
            return y
    first=next(iter(m.mod.graph.nodes))
    dynamic={first}
    for v in m.mod.graph.nodes:
        if any(x in dynamic for x in v.all_input_nodes):dynamic.add(v)
    border={u for v in dynamic for u in v.all_input_nodes if u not in dynamic}
    fc=Counter(str(u.target) for u in border if u.op!='get_attr')
    print('total',len(list(m.mod.graph.nodes)),'dynamic',len(dynamic),'border',len(border),fc.most_common(32))
    print('ops',Counter(str(u.target) for u in dynamic).most_common(32))
    print('first',first,'shapes',m.x.size(),[v.shape for v in m.out])
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(20):m.graph.replay()
    torch.cuda.synchronize()
    print('graph',1000*(time.perf_counter()-start)/20)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        g=torch.cuda.CUDAGraph()
        events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        t=Timed(m.mod);t.where=[]
        t.run(*m.inp)
        stream.synchronize()
    times=Counter()
    detail=Counter()
    for (_,p),(v,e) in zip(t.where,t.where[1:]):
        t=p.elapsed_time(e)
        if v.op=='call_function':
            times[(v in dynamic,str(v.target))]+=t
            detail[(v in dynamic,str(v.target),str(v.meta.get('val','').shape if isinstance(v.meta.get('val'),torch.Tensor) else ''))]+=t
    print('times',[((k,v),round(t,1)) for (k,v),t in times.most_common(15)])
    print('detail',[(k,round(t,2)) for k,t in detail.most_common(20)])
    print('constants',[(k,round(t,2)) for k,t in times.most_common() if not k[0]][:16])
with torch.inference_mode():
    for m in [net.main,net.aux]:profile(m)
    net.fresh()
    pol=Patrol10()
    vals=[]
    for i in range(48):
        pair=warm[i%8]
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        features=net.eval(pair)
        mid=time.perf_counter_ns()
        results=[pol.process(im,*x) for (im,_),x in zip(pair,features)]
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        vals.append([(mid-start)/1e6,(end-mid)/1e6,sum(len(t[-1]) for t in features)])
    print('eval times',np.percentile(vals,[0,50,95,100],axis=0))
