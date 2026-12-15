"""Optional post-run, cross-check old source clip against master packets. No simulator calls."""
import sys
from pathlib import Path
import numpy as np
if __package__:
    from . import rebuild as b
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import rebuild as b


def positions(clock,requested):
    if not b.cut.increasing(clock) or not b.cut.increasing(requested) or len(requested)==0:
        raise ValueError('clock')
    i=clock.searchsorted(requested)
    if i[-1]>=len(clock) or not b.cut.exact(clock[i],requested) or np.any(np.diff(i)!=1):
        raise ValueError('contiguous packets')
    return i


def check(backup,kit,clip):
    p=b.lib.helper(kit)
    manifest=p.pinned(kit,Path('inputs.json'),b.KIT)
    sim,primary=p.indexes(backup)
    plan=p.pinned(backup,Path('待传清单.json'),p.PLAN)
    archived=p.read(b.source(p,backup,sim,b.PREFIX+'输入.json'))['source']
    ref,=[row for row in plan['entries'] if row['relative_to_authorized_root'].endswith('/整理/主操作段_原频率.npz')]
    p.require(clip.name=='主操作段_原频率.npz' and archived==ref['sha256']==p.sha(clip)
              and clip.resolve()==clip and clip.stat().st_size==ref['bytes'],'source hash')
    master=p.check_file(backup,primary['全场母源.npz'])
    rows={}
    with np.load(clip,allow_pickle=False) as part,np.load(master,allow_pickle=False) as full:
        p.require(part['state_fields'].tolist()==['position','velocity','effort','motor_temp',
                  'pcb_temp','state_num','err_num','heart'],'schema')
        for k in ('joint_names','target_fields','imu_fields'):
            p.require(part[k].tolist()==full[k].tolist(),'columns '+k)
        p.require(part['cmd_fields'].tolist()==['x','y','yaw'] and full['cmd_fields'].tolist()==['vx','vy','yaw_rate'],'SE2 names')
        for k,prefix in [('imu','raw_imu_'),('state',''),('target','raw_target_'),('cmd','raw_cmd_')]:
            ids=positions(full[prefix+'send_ns'],part[k+'_board_ns'])
            arrival=full[prefix+'mono_ns'][ids]-part[k+'_host_mono_ns']
            if k=='state':
                data=np.stack([full[f][ids] for f in
                       ('q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart')],axis=2)
            else:data=full['raw_'+k][ids]
            p.require(b.cut.exact(data,part[k]),k+' values')
            rows[k]=dict(packets=len(ids),first=int(ids[0]),last=int(ids[-1]),fields=list(data.shape[1:]),
                changed_arrival=int(np.count_nonzero(arrival)),master_minus_clip_min_ns=int(arrival.min()),
                master_minus_clip_max_ns=int(arrival.max()))
        cases=b.extract(p,full)
        v=part['target'][:,3,4]
        switches=part['target_board_ns'][np.flatnonzero((v[:-1]==3)&(v[1:]==5))+1]
        p.require(switches[-4:].tolist()==[m['at'] for _,m in cases[::2]],'switches')
        clips=[]
        for at,(fields,_) in zip(switches[-4:],cases[::2],strict=True):
            host=part['target_host_mono_ns'][part['target_board_ns'].searchsorted(at)]
            row={}
            for k in ['imu','state','target']:
                i=part[k+'_board_ns'].searchsorted(at)-1
                ix=b.cut.prefix_ids(part[k+"_board_ns"],part[k+"_host_mono_ns"],at,host,True)
                p.require(b.cut.exact(part[k+"_board_ns"][ix],fields[k+"_board_ns"]),"clip prefix "+k)
                row[k]=int(part[k+'_host_mono_ns'][i]-host)
            clips.append(row)
    sha={r['sha256'] for r in sim.values()}|{r['sha256'] for r in plan['entries']}
    found=[r for r in manifest['rows'] if r['sha256'] in sha]
    return dict(clip_last_arrival_minus_trigger_ns=clips,clip=archived,master=p.sha(master),streams=rows,switches=switches.tolist(),
        matched_kit_files=len(found),nonempty_matches=sum(r['bytes']>0 for r in found),
        kit_files=len(manifest['rows']),indexed_entries=len(sim))


if __name__=='__main__':
    import json
    print(json.dumps(check(*(Path(x).absolute() for x in sys.argv[1:])),indent=2,sort_keys=True))
