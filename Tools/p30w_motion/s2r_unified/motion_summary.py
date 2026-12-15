"""Cross-check the frozen arm, phase clocks, packet counts and reference trajectories."""
from pathlib import Path
from statistics import mean
import sys,json
from s2r_frameguard.motion_summary import read
from .motion_run import sha, output, require,save, FIT, PIN, rank

def audit(root):
    cfg=json.loads((root/'冻结.json').read_text())
    require(cfg['parent']==PIN and cfg['table']==sha(root/'标定.csv')
            and cfg['ranking']==sha(root/'排名.csv')
            and sha(root/'冻结.json')==json.loads((root/'来源.json').read_text())['frozen'],'commit')
    tab={p.stem:read(p) for p in root.glob('*.csv')}
    ranking=rank(tab['标定'])
    best=next(r['mm'] for r in ranking if r['eligible'] and r['mm'])
    require(best==cfg['chosen'] and cfg['overall']==ranking[0]['mm']
            and cfg['arms']==[['y',0],['y',best],['y',-best],['x',best]],'choice')
    sizes={'运行':56,'载荷':68,'转向':56,'边沿':168,'逐轴':68*16,'整场':4,'全场逐轴':4*19,'侧移':12,'分段':84}
    for k,n in sizes.items():require(len(tab[k])==n,k+' coverage')
    def take(name,pair):
        return [r for r in tab[name] if [r['direction'],r['mm']]==pair]
    baseline,candidate=cfg['arms'][:2]
    seeds={r['key']:r for r in take('运行',baseline)}
    require(len(seeds)==10,'inputs')
    protected=('seed','steps','seed_state','mit_time','input_sha','shaped','start','protected','total','mass')
    for r in tab['运行']:
        require(all(r[k]==seeds[r['key']][k] for k in protected),'inconsistent inputs')
    groups=[]
    for group,names in [('fit',FIT),('supplemental',('C448',)),('D',('D7','D8','D9','D10'))]:
        for pair in cfg['arms']:
            turns=[r for r in take('转向',pair) if r['clip'] in names]
            require(tuple(r['clip'] for r in turns)==names,'turns')
            row=dict(group=group,direction=pair[0],mm=pair[1],n=len(turns))
            for edge in ('on','off','rest'):
                events=[r for r in take('边沿',pair) if r['clip'] in names and r['edge']==edge]
                require(len(events)==len(turns),'edges')
                supported=[r for r in events if r['error_ms'] is not None]
                row[edge+'_n']=len(supported)
                row[edge+'_mae_ms']=mean(abs(r['error_ms']) for r in supported) if supported else None
                row[edge+'_within4']=sum(r['low_ms']>=-4 and r['high_ms']<=4 for r in supported)
            for k in ('start_w','stop_w','start_deg','stop_deg','whole_deg','whole_w','brake_abs','leg','wheel'):
                row[k]=mean(r[k] for r in turns)
            row['worst_brake']=max(r['brake_abs'] for r in turns)
            groups.append(row)
    output(root,'分组',groups)
    axes=[]
    for before,after in zip(take('全场逐轴',baseline),take('全场逐轴',candidate),strict=True):
        require(before['axis']==after['axis'] and before['unit']==after['unit'],'axis')
        axes.append(dict(axis=before['axis'],unit=before['unit'],baseline=before['rmse'],trial=after['rmse'],
                         delta=after['rmse']-before['rmse'],mit_base=before['mit_rmse'],mit_trial=after['mit_rmse']))
    output(root,'D逐轴差',axes[:16])
    controls=[dict(direction=d,mm=mm,**{k:mean(r[k] for r in take('侧移',[d,mm]))
              for k in ('rate','yaw_deg','leg','wheel','mit_leg','mit_wheel')}) for d,mm in cfg['arms'][:2]]
    summary=dict(device='P30W-C0-HW0D3',adopted=False,blind=False,config=cfg,
                 primary_runs=len(tab['运行']),steps=sum(r['steps'] for r in tab['运行']),
                 protected=protected,groups=groups,C_nonturn=controls,D_axes=axes[:16],
                 D_full=tab['整场'],sources={p.name:sha(p) for p in sorted(root.iterdir())
                             if p.suffix in ('.csv','.json')})
    save(root/'汇总.json',summary)
    print('VERIFIED',summary['primary_runs'],summary['steps'],best)

if __name__=='__main__':audit(Path(sys.argv[1]))
