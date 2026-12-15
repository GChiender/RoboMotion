import os,sys,time,hashlib,json
from collections import Counter,defaultdict
def reject(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline')
sys.addaudithook(reject)
from s2r_rgb import fresh
from s2r_contact.rgb_graph import make_op,recapture
pairs,_=fresh.verified()
sys.path.insert(0,str(fresh.V))
from policy10 import Patrol10
from overlap9 import overlap,build,cv2,torch
from source import read
import numpy as np
torch.set_num_threads(1); cv2.setNumThreads(1)
warm=[[read(c,60,idx) for c in ('video0','video2')] for idx in range(67,75)]
net=overlap(build(),warm[:2])
for m in [net.main,net.aux]:
    v=next(q for q in m.mod.graph.nodes if str(q.target)=='aten.sum.dim_IntList' and tuple(q.meta['val'].shape)[1:2]==(32,))
    print(v,v.args)
    for depth in range(5):
        print([(str(q.target),q.meta['val'].shape,q.meta['val'].dtype,q.meta['val'].stride()) for q in v.all_input_nodes]);v=v.all_input_nodes[0]
op=make_op()
changed=[recapture(m,op)[0] for m in [net.main,net.aux]]
base=[(m.graph,m.out,m.mod) for m in [net.main,net.aux]]
roi=net.dense.model.roi_heads
print('masks',roi.has_mask())
for switch in ('base','candidate','without_mask'):
    if switch=='without_mask' and roi.has_mask():roi.mask_roi_pool=None
    for m,(g,o,_) in zip([net.main,net.aux],base if switch=='base' else changed):
        m.graph=g;m.out=o
    net.fresh()
    pol=Patrol10()
    vals=[]
    hashes=[]
    for i in range(32):
        pair=warm[i%8]
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        features=net.eval(pair)
        mid=time.perf_counter_ns()
        results=[pol.process(im,*x) for (im,_),x in zip(pair,features)]
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        vals.append([(mid-start)/1e6,(end-mid)/1e6,sum(len(t[-1]) for t in features)])
        hashes.append(hashlib.sha256(json.dumps([features,results],sort_keys=True).encode()).hexdigest())
    if switch=='base':reference=hashes
    print(switch,'timing',np.percentile(vals,[0,50,95,100],axis=0),'hashes',sum(h!=r for h,r in zip(hashes,reference)))
