from s2r_reserve import fast_pair as ref
from collections import Counter
ref.camera.offline()
net,warm,meta=ref.camera.setup(ref.VISION)
import torch
from torch.fx import Interpreter
for sub in (net.main,net.aux):
 nodes=list(sub.mod.graph.nodes)
 print('num',len(nodes),flush=True)
 dep=set()
 for u in nodes:
    if not dep or u.op=='output' or any(x in dep for x in u.all_input_nodes):dep.add(u)
 print('const',len(nodes)-len(dep),Counter(str(u.target) for u in nodes if u not in dep and u.op=='call_function').most_common(50))
 print('mut',Counter(str(u.target) for u in nodes if u not in dep and getattr(getattr(u.target,'_schema',None),'is_mutable',False)))
 names=set()
 for u in nodes:
    if 'weighted_sum' in str(u.target):
        print('sum',u.args)
        before=u.args[0]
        if before.target not in names:
            idx=nodes.index(u)
            for q in nodes[idx-29:idx+2]: print(q.name,q.target,q.args,str(q.kwargs)[:50])
            names.add(before.target)
 class Spy(Interpreter):
    def run_node(self,n):
        t=super().run_node(n)
        if 'grid_sampler' in str(n.target) or 'weighted_sum' in str(n.target):
            args,_=self.fetch_args_kwargs_from_env(n)
            print(n.name,[(x.dtype,list(x.shape),x.stride()) for x in args if isinstance(x,torch.Tensor)],t.dtype,list(t.shape))
        return t
 with torch.inference_mode():Spy(sub.mod).run(*sub.inp)
