"""Create a new scripted request at the actual graph tick. Never relabel a received reply."""
from s2r_cycle import dispatch_cases as dc

def proposals(mode,case,key,steps,t):
    if type(t)!=int or t<0 or t%20 or mode not in ('hybrid','gpt'):raise ValueError('dispatch event')
    kinds=[case] if mode=='gpt' else [case,case if case in dc.INVALID else 'normal']
    if case=='no_models':return []
    if case in dc.FALLBACK:
        if mode!='hybrid':raise ValueError('unsupported fallback')
        kinds=['timeout' if case=='local_timeout' else 'disconnect','normal']
    names=['gpt_script'] if mode=='gpt' else ['local_script','gpt_script']
    return [dc.proposal(n,k,key+':0:0:t'+str(t),steps) for n,k in zip(names,kinds,strict=True)]

def bind(graph):
    from unittest.mock import patch
    original=graph.tick
    def tick(t,*args,**kwargs):
        def initial(mode,case,key,steps):
            if key!=graph.g.key or graph.last is not None:raise ValueError('unexpected proposal')
            return proposals(mode,case,key,steps,t)
        with patch.object(dc,'providers',initial):return original(t,*args,**kwargs)
    graph.tick=tick
