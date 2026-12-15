"""One map, one row. Reuses the original layout signature, and pairs clean baselines only."""
import sys
from pathlib import Path
from .audit import read,csv_out,require,sha,trials

def run(base,src,out):
    require(sha(base/'SHA256SUMS')==trials.PRIOR,'prior archive')
    main=src/'全量复核'
    data={k:read(main/(k+'.csv')) for k in ('任务','复位','点检','回执')}
    for k,rows in data.items():
        archive=src/('复核/'+k+'.csv')
        if archive.is_file():
            prefix=read(archive)
            require(rows[:len(prefix)]==prefix,'disagrees with historic decision')
    sites=read(base/'逐图三组.csv')
    active={k:[r for r in a if r['digits']=='4' and r['method']=='clean'] for k,a in data.items()}
    lookup={a['site']:a for a in active['任务']}
    require(80==len(lookup)==len({s['shape'] for s in sites})==len({s['trace'] for s in lookup.values()}),'coverage')
    shadow={(a['site'],int(a['digits'])):a for a in read(src/'前缀/正常窗口.csv')}
    report=[]
    for s in sites:
        key=s['site']
        a=lookup[key]
        require(s['lens_trace']==a['prior_trace']==shadow[key,4]['source'],'baseline')
        require(a['window']==shadow[key,4]['first_veto'],'prefix decision')
        signed=sum(int(p['signed']) for p in active['点检'] if p['site']==key)
        if int(a['strict']):require(signed==3 and a['resumes']=='1','completion')
        row=dict(site=key,label=s['label'],cohort=s['cohort'],shape=s['shape'],baseline=s['lens'],
            strict=a['strict'],reason=a['reason'],review=a['review'],steps=a['steps'],photos=a['photos'],
            signed=signed,resumes=a['resumes'],distance_m=a['distance_m'],home_mm=a['home_mm'],
            clearance_m=a['clearance_m'],end_ms=a['end_ms'],trace=a['trace'],prior_trace=a['prior_trace'])
        for d in range(2,7):row['veto_d'+str(d)]=shadow[key,d]['blocked']
        report.append(row)
    csv_out(out,report)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
