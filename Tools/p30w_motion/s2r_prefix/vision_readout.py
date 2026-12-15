"""Summarize historical camera observations. No image export."""
from pathlib import Path
import sys,json
import numpy as np
from . import vision_motion as run
from .vision_math import select
from .vision_motion import CAMS,SCENES,SCANS,MS,sha,require,write,table,ROOT,HERE


def controls(a,group):
    return [r for r in a if (r['event'] in ('Q30','Q140','Q300') if group=='Q' else r['event']==group)]


def summaries(rows,events):
    reference=[]; windows=[]; stops=[]
    for c in CAMS:
        a=[r for r in rows if r['cam']==c and r['scan']=='raw11']
        for group in ('Q30','Q140','Q300','Q'):
            take=controls(a,group)
            q=[r for r in take if r['state']=='ok' and r['quiet']]
            require(len(q)>0,'no control')
            stats={k:float(np.percentile([abs(x[k]) for x in q],95)) for k in
                   ('flow_px','residual_px','horiz','scale_rate')}
            stats['gain_px']=float(np.percentile([x['gain_px'] for x in q],95))
            reference.append(dict(cam=c,group=group,total=len(take),accepted=len(q),**stats))
        for e in SCENES:
            origin,=[s for s in events if s['event']==e]
            q=[r for r in a if r['event']==e]
            selected=select(q,origin['anchor_ns'],origin['bound_host_ns'])
            for stage,r in selected.items():
                require(r is not None,'event coverage')
                if stage=='available':require(r['eligible']==1,'late support')
                vary=[s for s in rows if s['event']==e and s['cam']==c and s['seq']==r['seq']]
                require(tuple(s['scan'] for s in vary)==SCANS and all(s['state']==r['state'] for s in vary),'variants')
                keep=['seq','begin_ms','end_ms','rx_ms','eligible','quiet','gyro_peak','wheel_peak','gyro_z',
                      'optic_z','flow_px','residual_px','tx','ty','horiz','gain_px','scale_rate']
                data={k:r.get(k) for k in keep}
                for k in ('residual_px','tx','horiz','gain_px'):
                    data[k+'_lo']=min((s[k] for s in vary if k in s),default=None)
                    data[k+'_hi']=max((s[k] for s in vary if k in s),default=None)
                for k,h in stats.items():
                    data[k+'_higher']=int((abs(r[k]) if k!='gain_px' else r[k])>h) if k in r else None
                windows.append(dict(event=e,cam=c,stage=stage,state=r['state'],**data))
            if len(e)==2:continue
            early=[r for r in q if r['begin_ms']>=0 and r['end_ms']<=500]
            valid=[r for r in early if r['state']=='ok']
            require(len(valid)>0,'no tail')
            durations=np.array([(r['end']-r['begin'])*1e-9 for r in valid])
            optic=np.array([r['optic_z'] for r in valid])
            gyro=np.array([r['gyro_z'] for r in valid])
            stops.append(dict(event=e,cam=c,valid=len(valid),total=len(early),start_ms=valid[0]['begin_ms'],
                end_ms=valid[-1]['end_ms'],duration_ms=1000*sum(durations),first_seq=valid[0]['prior'],last_seq=valid[-1]['seq'],
                rmse_rad_s=np.sqrt(np.mean((optic-gyro)**2)),sum_optic_deg=np.degrees(optic@durations),
                sum_gyro_deg=np.degrees(gyro@durations),quiet=sum(r['quiet'] for r in valid),
                missing=' '.join(str(r['seq']) for r in early if r['state']!='ok') or 'none'))
    return reference,windows,stops


def create(out):
    rows,images,events=run.read()
    ref,windows,stops=summaries(rows,events)
    for cam in CAMS:
        partial=[r['accepted'] for r in ref if r['cam']==cam]
        require(partial==[59,59,59,177],'reference partition')
    require(len({(r['cam'],r['seq']) for r in images})==len(images)==566,'archive frame count')
    require((len(rows),len(events),len(ref),len(windows),len(stops))==(1324,9,8,48,8),'count')
    require({(r['cam'],r['seq']) for r in rows if r['state']!='ok'}=={('video0',5032)},'missing')
    run.export(out,rows,images,events)
    for name,data in [('参考',ref),('窗口',windows),('停后',stops)]:table(out/(name+'.csv'),data)
    proof={
        'device':'P30W-C0-HW0D3','session':'D','raw_inputs':{
        'D_session':run.source.SOURCES['D'][2][0],'D_launch':run.PIN,
        'whole_source':run.source.PINS[run.MOTHER],'D_rgb':run.CLOCKS['D'][1],
        'D_gamepad':run.source.PINS[run.source.PAD],'camera_model':sha(run.eyes.LENS/'模型.csv'),
        'camera_fit':sha(run.eyes.LENS/'冻结.json')},
        'scans':SCANS,'raw_jpegs':len(images),'events':len(events),'rows':len(rows),
        'base':sum(r['scan']=='raw11' for r in rows),
        'usable_base':sum(r['scan']=='raw11' and r['state']=='ok' for r in rows),
        'eligible_rows_main':sum(bool(r['eligible']) for r in rows if r['scan']=='raw11'),
        'openings':list(SCENES[:2]),'rests':list(SCENES[2:]),'metric_speed':False,
        'video_issued':False,'simulated':False,'live_device':False,
        'files':{p.name:sha(p) for p in sorted(out.glob('*.csv'))},
        'source':{p.name:sha(p) for p in sorted([*Path(__file__).parent.glob('vision*.py'),HERE/'plan.md'])},
        'opencv':run.cv2.__version__,'numpy':np.__version__}
    write(out/'核验.json',proof)
    print(proof['raw_jpegs'],proof['base'],proof['usable_base'],proof['rows'])


if __name__=='__main__':create(Path(sys.argv[1]))
