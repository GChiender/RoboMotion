"""Audit protected fields, summarize all arms without selecting against validation data."""
from pathlib import Path
from statistics import mean
import sys,json
from .motion import FIT,FIELDS
from .motion_run import output,require,real,sha,PIN

def read(path):
    def parse(v):
        if not v:return None
        try:return int(v)
        except ValueError:
            try:return float(v)
            except ValueError:return v
    return [{k:parse(v) for k,v in row.items()} for row in real.load_rows(path)]

def table(root):
    cfg=json.loads((root/'冻结.json').read_text())
    require(cfg['parent']==PIN and sha(root/'标定.csv')==cfg['table_sha'] and
            sha(root/'排名.csv')==cfg['rank_sha'] and sha(root/'冻结.json')==json.loads((root/'来源.json').read_text())['frozen'],'fit changed')
    cells={f.stem:read(f) for f in root.glob('*.csv')}
    arms=[tuple(v) for v in cfg['checks']]
    def take(k,arm):
        return [r for r in cells[k] if (r.get('mode',('native' if r.get('arm')=='base' else r.get('arm'))),r['pct'])==arm]
    guarded=('input_sha','start','steps','seed','seed_state','shaped','mit_time','protected','total','mass')
    seeds={v['key']:v for v in take('运行',arms[0])}
    require(len(seeds)==10,'inputs')
    for row in cells['运行']:
        require(all(row[k]==seeds[row['key']][k] for k in guarded),'changed model input')
    rows=[]
    for group,names in [('cal',FIT),('C_extra',('C448',)),('D',('D7','D8','D9','D10'))]:
        for arm in arms:
            s=[x for x in take('转向',arm) if x['clip'] in names]
            require(len(s)==len(names),'coverage')
            agg=dict(group=group,mode=arm[0],pct=arm[1],n=len(s))
            for k in (*FIELDS,'leg','wheel','mit_leg','mit_wheel','gyro','tilt'):
                agg[k]=mean(y[k] for y in s)
            for k in ('start_end','stop_end','whole_end'):agg[k+'_mae']=mean(abs(y[k]) for y in s)
            for edge in ('on','off','rest'):
                events=[r for r in take('边沿',arm) if r['clip'] in names and r['edge']==edge]
                require(len(events)==len(names),'edge')
                valid=[x for x in events if x['error_ms'] is not None]
                agg[edge+'_pairs']=len(valid)
                agg[edge+'_mae_ms']=mean(abs(x['error_ms']) for x in valid) if valid else None
                agg[edge+'_within4']=sum(x['low_ms']>=-4 and x['high_ms']<=4 for x in valid)
            rows.append(agg)
    output(root,'分组',rows)
    full=[]
    for arm in arms:
        legacy,=take('历史时钟',arm)
        modern,=take('整场',arm)
        act=take('制动',arm)
        axes=take('全场逐轴',arm)
        require(len(axes)==19 and len(act)==4,'legacy')
        wheels=axes[12:16]
        leg=axes[:12]
        total=dict(mode=arm[0],pct=arm[1],yaw200=modern['yaw_deg'],rate200=modern['rate'],
                 yaw50=legacy['yaw_rmse_deg'],rate50=legacy['gyro_z_rmse'],gyro50=legacy['gyro_rmse'],
                 tilt50=legacy['tilt_deg'],end50=legacy['yaw_end_deg'],leg50=legacy['leg_rmse'],
                 wheel50=legacy['wheel_rmse'],mit_leg=legacy['mit_leg_rmse'],mit_wheel=legacy['mit_wheel_rmse'],
                 worst_leg=max(x['rmse'] for x in leg),worst_wheel=max(x['rmse'] for x in wheels),
                 brake_mae=mean(x['abs_deg'] for x in act),brake_max=max(x['abs_deg'] for x in act),
                 mit_delay_ms=mean(abs(x['trigger_delta_ms']) for x in take('切换',arm)))
        full.append(total)
    output(root,'整场对照',full)
    cross=[]
    for arm in arms[:2]:
        group=take('侧移',arm)
        require(len(group)==6,'non-turns')
        cross.append(dict(mode=arm[0],pct=arm[1],**{k:mean(v[k] for v in group)
            for k in ('rate','gyro','yaw_deg','tilt_deg','leg','wheel','mit_leg','mit_wheel')}))
    a,b=arms[:2]
    axes=[]
    for native,trial in zip(take('全场逐轴',a),take('全场逐轴',b),strict=True):
        require(native['axis']==trial['axis'],'axis order')
        axes.append(dict(axis=native['axis'],unit=native['unit'],baseline=native['rmse'],trial=trial['rmse'],
              delta=trial['rmse']-native['rmse'],mit_base=native['mit_rmse'],mit_trial=trial['mit_rmse']))
    output(root,'D逐轴差',axes)
    summary=dict(config=cfg,device='P30W-C0-HW0D3',deployed=False,blind=False,adopt=False,
         primary_runs=len(cells['运行']),legacy_recheck=len(full),steps=sum(x['steps'] for x in cells['运行']),
         protected=list(guarded),all_arms=rows,continuous_D=full,C_nonturn=cross,axes=axes,
         real_packets=dict(imu=take('整场',a)[0]['n'],pad_edges=len(cells['手柄'])),
         sources={p.name:sha(p) for p in sorted(root.iterdir()) if p.suffix in ('.csv','.json')})
    with (root/'汇总.json').open('x') as f:
        json.dump(summary,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    print('verified',summary['primary_runs'],len(full),summary['steps'])

if __name__=='__main__':table(Path(sys.argv[1]))
