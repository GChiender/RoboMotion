"""Construct a faster graph in memory; preserve reference CUDA graphs for paired validation."""
from .rgb_kernel import Fuse
from s2r_rgb.inputs import require


def make_op():
    fused=Fuse()
    def weighted_sum(x0,x1,x2,x3,w):
        return fused(x0,x1,x2,x3,w.float().contiguous())
    return weighted_sum


def rewrite(mod,inputs,op):
    import torch
    from torch.fx import Graph,GraphModule
    aten=torch.ops.aten
    nodes=list(mod.graph.nodes)
    require(len(inputs)==sum(v.op=="placeholder" for v in nodes),"inputs")
    graph=Graph()
    root=torch.nn.Module()
    remap={}
    total=0
    for node in nodes:
        if node.op=='get_attr':
            remap[node]=graph.get_attr(node.target)
            root.register_buffer(node.target,getattr(mod,node.target),persistent=False)
        else:
            if node.target==aten.sum.dim_IntList and list(node.args[1])==[-1]:
                mul=node.args[0]
                if mul.target==aten.mul.Tensor and mul.args[0].target==aten.view.default:
                    view,w=mul.args
                    cat=view.args[0]
                    if cat.target==aten.stack.default and cat.args[1]==-2 and len(cat.args[0])==4:
                        require(node.kwargs in ({},{'dtype':torch.float32}) and len(node.args)==2 and not mul.kwargs,'sum contract '+str((node.args,node.kwargs,mul.kwargs)))
                        remap[node]=graph.call_function(op,tuple(remap[v] for v in [*cat.args[0],w]))
                        total+=1
                        continue
            remap[node]=graph.node_copy(node,lambda x:remap[x])
    graph.eliminate_dead_code()
    model=GraphModule(root,graph)
    return model,dict(before=len(nodes),after=len(list(graph.nodes)),folded=0,replaced=total)


def recapture(net,op):
    import torch,time
    with torch.inference_mode():
        src=net.mod
        probes=[torch.zeros_like(net.x),torch.ones_like(net.x),torch.randn_like(net.x),torch.rand_like(net.x)]
        gold=[[x.clone() for x in net.run(p)] for p in probes]
        mod,meta=rewrite(src,net.inp,op)
        print('graph',meta,flush=True)
        require(meta['replaced']==12,'unsupported detector')
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):mod(*net.inp)
            candidate=torch.cuda.CUDAGraph()
            with torch.cuda.graph(candidate,stream=stream):outputs=mod(*net.inp)
            for p,target in zip(probes,gold):
                net.x.copy_(p)
                candidate.replay()
                for y,v in zip(outputs,target,strict=True):
                    torch.testing.assert_close(y,v,rtol=0,atol=0,equal_nan=True)
            for name,g in [('original',net.graph),('optimized',candidate)]:
                stream.synchronize()
                start=time.monotonic_ns()
                for _ in range(32):g.replay()
                stream.synchronize()
                meta[name+'_ms']=(time.monotonic_ns()-start)/32e6
            print('verified',meta,flush=True)
        torch.cuda.current_stream().wait_stream(stream)
    return (candidate,outputs,mod),meta
