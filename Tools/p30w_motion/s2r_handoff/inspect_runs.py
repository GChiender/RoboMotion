"""Check recrossings, position references, exact paired prefixes and archive all distinct layouts."""
from pathlib import Path
import sys
import numpy as np
from s2r_dispatch.collate import load,read,sha,csv_out,require,write
from . import routes as m,unseen


def main(parent):
    scenes={**load(m.g.HISTORY),**load(parent/'地图.json'),**load(parent/'新图/地图.json')}
    require(len(scenes)==70 and unseen.extra()==load(parent/'新图/地图.json'),'layout')
    rows=[]
    for k,s in sorted(scenes.items()):
        shape=m.g.footprint(s['size'],s['boxes'])
        _,tasks=m.g.sim.gc.plan(s)
        pts=[s['start']]+[x[1] for x in tasks if not x[3]]
        require(np.allclose(pts[0],pts[-1]) and len(s['points'])==3,'mission')
        rows.append(dict(site=k,label=s['label'],family=s['family'],challenge=s['challenge'],size_x=s['size'][0],
             size_y=s['size'][1],boxes=len(s['boxes']),legs=len(pts)-1,metres=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum(),
             occupancy=shape,origin='new' if k>='P85' else 'dev' if k>='P81' else 'prior'))
    require(len(set(r['occupancy'] for r in rows))==len(rows),'duplicate')
    csv_out(parent/'全部环境.csv',rows)
    write(parent/'全部地图.json',scenes)
    flags=[];anchors=[]
    for folder in (parent,parent/'新图'):
        for row in load(folder/'运行.json'):
            base=folder/row['surface']/row['rule']/row['folder']
            with np.load(base/'hold.npz') as h:
                v=h['peak_xy'][160:]
                w=h['peak_spin'][160:]
                c=h['clock'][160:]
            with np.load(base/row['name']/'trace.npz') as f:
                o=f['observations']
            keys={k:row[k] for k in ('site','surface','rule','model','case')}
            ack=[x for x in read(folder/'到位.csv')+read(folder/'恢复.csv')
                 if all(x[k]==s for k,s in keys.items())]
            for t in np.flatnonzero((c[:,10]>0)&np.r_[False,c[:-1,10]==0]):
                anchors.append(dict(**keys,at_ms=int(c[t,0]),max_angle=float(abs(c[t,1:5]).max()),
                         outside=int((abs(c[t,1:5])>=12.49).sum()),max_velocity=abs(c[t,5:9]).max()))
            for segment in read(folder/'切换.csv'):
                if segment['break_after']!='1' or not all(segment[k]==s for k,s in keys.items()):continue
                a=(int(segment['at_ms'])+int(segment['confirm_ms']))//20
                b=int(segment['end_ms'])//20
                bad=np.flatnonzero((v[a:b]>.01)|(w[a:b]>.05))+a
                require(len(bad),'recrossing')
                flags.append(dict(**keys,zero_ms=segment['at_ms'],initial_ms=20*a,begin_ms=20*bad[0],
                    end_ms=20*(bad[-1]+1),bad_ticks=len(bad),mm_s=v[bad].max()*1000,xyz=w[bad].max(),
                    permitted=int(o[bad,17].sum()),requested_moves=0,
                    next_event_ms=min([int(x['ms']) for x in ack if int(x['ms'])>a*20],default=None)))
                with np.load(base/row['name']/'trace.npz') as f:
                    require(not f['requested'][bad].any() and (abs(f['command'][bad])<=1.e-10).all(),'move')
    csv_out(parent/'再超限.csv',flags)
    csv_out(parent/'固定参考.csv',anchors)
    groups=read(parent/'同状态/停车.csv')
    for i in range(0,len(groups),3):
        earlier=None
        for r in groups[i:i+3]:
            file=parent/'同状态'/'{site}_{surface}_{model}_{case}_{rule}.npz'.format(**r)
            require(r['data_sha']==sha(file),'sha')
            with np.load(file) as f:
                prefix=f['elapsed'][:2*int(r['zero_ms'])]
                data=np.r_[f['initial'],prefix.flatten()]
                if earlier is not None:np.testing.assert_array_equal(data,earlier)
                earlier=data
    print('Reviewed',len(rows),len(flags),len(anchors),len(groups)//3)


if __name__=='__main__':main(Path(sys.argv[1]))
