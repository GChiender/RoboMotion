"""Cross-check all 64 negative rear-alarm trials with both filters loaded."""
from pathlib import Path
import sys,tempfile
from s2r_frontier.bundle import sha,require
from .context import load
from . import agent,experiment

def replay(g,n):
    if g not in ('单穿','空场'):raise ValueError('only the two untriggered cohorts')
    orig=load(agent.BASE/g/'设计.json')
    require(orig==experiment.plan(g,'pose'),'old config')
    expected=load(agent.BASE/g/'回执.json')
    both=experiment.plan(g,'combined')
    require(both['standstill']['versions']==load(agent.BASE/'后向/设计.json')['standstill']['versions'],'combined inputs')
    require(dict(both,standstill=orig['standstill'])==orig,'unexpected change')
    with tempfile.TemporaryDirectory(prefix='both-in-simulation-') as d:
        root=Path(d)/g
        experiment.invoke(root,n,both)
        require(load(root/'回执.json')==expected,'different result')
        for r in agent.read('驻停'+g):
            p=Path(d)/r['source']
            require(sha(p)==r['trace'] and sha(p.with_name('review.json'))==r['log'] and int(r['filter_ticks'])==0,'trace')
            out=next(f for f in p.parents if f.name=='lookout')
            for f,k in [(out/(r['site']+'-stand.npz'),'stand'),(out/'mask/alert'/(r['site']+'-rgb.npz'),'rgb')]:
                require(sha(f)==r[k],'changed '+k)
        print('MATCH both',g,len(expected),sha(root/'回执.json'),flush=True)

if __name__=='__main__':replay(sys.argv[1],int(sys.argv[2]))
