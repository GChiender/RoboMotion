"""Strict paired-edge and all-edge comparisons, preserving previous and newly missing rows."""
from pathlib import Path
import sys
import numpy as np
from .onset_run import MODES,read,load,require,csv_out,compare,sha,write


def run(resp,out):
    src=read(out/'逐边沿.csv')
    sims=read(out/'初态.csv')
    for r in sims:require(sha(out/r['file'])==r['sha256'],'run integrity')
    previous={(r['model'],r['age'],r['turn'],r['joint']):r for r in read(resp/'逐轴.csv') if r['observable']=='1'}
    for r in src:
        if r['mode']=='base':
            ref=previous[r['model'],r['age'],r['turn'],r['joint']]
            require(all(ref[k]==r[k] for k in ('delta','lo','hi','sim_ms','inside')) and ref['simulated']==r['status'],'prior')
    outrows=[]
    detail=[]
    for model in ('fit1','sr9'):
        for age in ('100','50','200'):
            for group in ['all','C','D','D1','D2','first','next']:
                for mode in MODES:
                    def ok(n):
                        if group=='first':return n in ('D1L','D1R','CL2','CR1')
                        if group=='next':return n in ('D2L','D2R','CL3','CR2')
                        return group=='all' or n.startswith(group)
                    g=[r for r in src if (r['age'],r['mode'],r['model'])==(age,mode,model) and ok(r['turn'])]
                    if not g:continue
                    d={r['turn']+'-'+r['joint'][:2]:(float(r['delta']),int(r['inside'])) if r['delta'] else None for r in g}
                    require(len(d)==len(g),'duplicate')
                    if mode=='base':original=d
                    vals=[v for v in d.values() if v is not None]
                    n=len(vals)
                    k=sum(x[1] for x in vals)
                    mean=lambda k:np.mean([float(r[k]) for r in g])
                    rms=lambda k:np.mean([float(r[k])**2 for r in g])**.5
                    key=dict(age=age,model=model,mode=mode,group=group)
                    row=dict(**key,count=len(g),moving=sum(r['status']=='preexisting_motion' for r in g),
                            ambiguous=sum(r['status']=='ambiguous_command' for r in g),
                            opposite=sum(r['status']=='opposite_motion' for r in g),
                            position=sum(r['channel']=='q' for r in g),
                            matched=n,ok=k,mae_ms=np.mean([abs(x[0]) for x in vals]) if n else None,
                            **compare(original,d),pre_mae_rms=mean('pre_error'),post_mae_rms=mean('post_error'),
                            pre_rms=rms('pre_error'),post_rms=rms('post_error'),sim_gate_median=np.median([float(r['sim_gate']) for r in g]),
                            real_gate_median=np.median([float(r['real_gate']) for r in g]),normal_n=mean('pre_force_n'),
                            abs_contact_nm=mean('pre_contact_abs_nm'))
                    require(row['count']==sum(row[j] for j in ('moving','ambiguous','opposite','position','matched')),'support')
                    outrows.append(row)
                    if group=='all':
                        for ident,y in d.items():
                            x=original[ident]
                            state=('common' if x else 'new') if y else ('lost' if x else 'neither')
                            detail.append(dict(**key,edge=ident,state=state,before=x[0] if x else None,after=y[0] if y else None,
                                before_ok=x[1] if x else None,after_ok=y[1] if y else None))
    csv_out(out/'配对.csv',detail)
    csv_out(out/'分组.csv',outrows)
    write(out/'复核.json',dict(verify=sha(Path(__file__)),runs=len(sims),comparisons=len(src),groups=len(outrows)))
    for r in outrows:
        if r['group']=='all' and r['age']=='100':
            print(r['model'],r['mode'],*[r[k] for k in ('moving','matched','ok','common','before_ok','after_ok')],
                  *[round(r[k],4) for k in ('pre_rms','post_rms','abs_contact_nm','sim_gate_median')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
