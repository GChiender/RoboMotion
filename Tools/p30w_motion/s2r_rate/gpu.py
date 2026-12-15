"""Rebuild only the fixed inference graphs. First input is the image buffer."""
import torch
from torch.fx import Graph, GraphModule, Interpreter


def specialize(mod, inputs):
    """Pre-evaluate fixed geometry, vocabulary and weights on the same device.

    Internal pre-capture helper. Only the first buffer may change after capture.
    The caller must compare all outputs before accepting a graph.
    """
    nodes=list(mod.graph.nodes)
    args=[u for u in nodes if u.op=='placeholder']
    if not args or len(args)!=len(inputs):
        raise ValueError('fixed input count')
    live={args[0]}
    # In-place writes can reach later readers via the destination's parent
    # while bypassing the return value of the mutating operator.
    for v in nodes:
        if not getattr(getattr(v.target,'_schema',None),'is_mutable',False):
            continue
        live.add(v)
        dst=v.args[0]
        while True:
            if dst.op in ('placeholder','get_attr'):
                raise ValueError('cannot mutate frozen inputs')
            live.add(dst)
            schema=getattr(dst.target,'_schema',None)
            if not schema or len(schema.returns)!=1 or schema.returns[0].alias_info is None:
                break
            dst=dst.args[0]
    for u in nodes:
        if u.op=='output' or any(v in live for v in u.all_input_nodes):
            live.add(u)
    keep={u for v in live for u in v.all_input_nodes
          if u not in live and u.op not in ('placeholder','get_attr')}
    fixed={}
    class Record(Interpreter):
        def run_node(self,node):
            value=super().run_node(node)
            if node in keep:
                if not isinstance(value,torch.Tensor):
                    raise ValueError('expected tensor')
                fixed[node]=value
            return value
    Record(mod).run(*inputs)
    root=torch.nn.Module()
    new=Graph()
    mapped={}
    for node in nodes:
        if node in fixed or (node.op=='get_attr' and any(u in live for u in node.users)):
            name='frozen_'+node.name
            value=fixed[node] if node in fixed else getattr(mod,node.target)
            root.register_buffer(name,value,persistent=False)
            mapped[node]=new.get_attr(name)
        elif node in live or node.op=='placeholder':
            mapped[node]=new.node_copy(node,mapped.__getitem__)
    return GraphModule(root,new)

def rewrite(mod):
    """Only match the 4-level stack used by our local optimized detector."""
    from .gpu_grid import grid
    graph=mod.graph
    pairs=0
    for v in list(graph.nodes):
        if getattr(v.target,'__name__','')!='weighted_sum':
            continue
        levels=v.args[:-1]
        if len(levels)!=4 or not all(u.target==torch.ops.aten.grid_sampler_2d.default
                                      and u.args[2:]==(0,0,False) and not u.kwargs for u in levels):
            raise ValueError('grid contract changed')
        with graph.inserting_before(v):
            w=graph.call_method('float',(v.args[-1],))
            args=([u.args[0] for u in levels],[u.args[1] for u in levels],w)
            v.replace_all_uses_with(graph.call_function(grid,args))
            pairs+=1
    if pairs!=12:
        raise ValueError('detector graph changed')
    graph.eliminate_dead_code()
    mod.recompile()
    return mod


@torch.inference_mode()
def capture(net, fused=True):
    from time import monotonic_ns
    probes=[torch.zeros_like(net.x),torch.ones_like(net.x),torch.randn_like(net.x),torch.rand_like(net.x)]
    gold=[[t.clone() for t in net.run(p)] for p in probes]
    mod=specialize(net.mod,net.inp)
    if fused:
        mod=rewrite(mod)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    bench=dict(before=len(net.mod.graph.nodes),after=len(mod.graph.nodes),fused=fused)
    with torch.cuda.stream(stream):
        for _ in range(3):
            mod(*net.inp)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            outputs=mod(*net.inp)
        for p,expected in zip(probes,gold,strict=True):
            net.x.copy_(p)
            g.replay()
            for out,ref in zip(outputs,expected,strict=True):
                torch.testing.assert_close(out,ref,rtol=0,atol=0,equal_nan=True)
        for name,graph in [('A1',net.graph),('B1',g),('B2',g),('A2',net.graph)]:
            stream.synchronize()
            start=monotonic_ns()
            for _ in range(32):
                graph.replay()
            stream.synchronize()
            bench[name]=(monotonic_ns()-start)/32e6
    torch.cuda.current_stream().wait_stream(stream)
    print('probe exact',bench,flush=True)
    return (g,outputs,mod),bench
