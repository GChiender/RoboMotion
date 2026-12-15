"""P37–42 static plan views from immutable MuJoCo trajectory logs."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def read(root):
    with (root.parent/'巡检索引/整圈96.csv').open(encoding='utf-8-sig') as f:
        index = {(x['layout'], x['variant']): x for x in csv.DictReader(f)
                 if x['split']=='new' and float(x['mu'])==1.0}
    rows = []
    for scene in json.loads((root/'layouts.json').read_text()):
        sid = scene['id']
        tracks, errors = [], []
        for folder, variant in [('base','v5'),('center','center')]:
            item = index[sid,variant]
            trace = root/folder/'mu_100'/f'{sid}.npz'
            meta = trace.with_suffix('.json')
            if (sha256(trace.read_bytes()).hexdigest()!=item['trajectory_sha256'] or
                    sha256(meta.read_bytes()).hexdigest()!=item['decision_sha256']):
                raise ValueError(f'index mismatch {trace}')
            doc = json.loads(meta.read_text())
            if item['passed']!='1' or not doc['result']['complete']:
                raise ValueError('expected completed runs')
            goals = [p for _,p,_,check in doc['tasks'] if check]
            np.testing.assert_allclose(goals,scene['points'])
            np.testing.assert_allclose(doc['tasks'][-1][1],scene['start'])
            with np.load(trace) as data:
                xy = data['plant'][:,:2]
            tracks.append(xy)
            errors.append(float(item['path_mm']))
        rows.append((scene,*tracks,errors))
    if [r[0]['id'] for r in rows] != [f'P{i}' for i in range(37,43)]:
        raise ValueError('expected P37–42')
    return rows


def render(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.lines import Line2D

    rows = read(root)
    ink, teal, ochre, muted = '#142E43','#006B70','#CD7423','#53697A'
    obstacle, wall = '#BACAD4','#698399'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'text.color':ink, 'path.simplify':False})
    fig = plt.figure(figsize=(16,12), facecolor='white')
    fig.text(.045,.94,'P30W   新图巡检轨迹',fontsize=25,weight='bold')
    fig.text(.955,.942,'μ = 1.00     /     仿真真值定位',ha='right',fontsize=17,color=teal)
    handles = [Line2D([],[],color=teal,lw=2.5,label='纠偏版轨迹'),
               Line2D([],[],color=ochre,lw=3,ls='--',label='原版轨迹'),
               Line2D([],[],color=ink,marker='s',ms=11,ls='',label='起点与返航点'),
               Line2D([],[],color=teal,marker='o',ms=11,ls='',label='巡点 1 → 2 → 3'),
               Patch(facecolor=obstacle,edgecolor=wall,label='障碍物')]
    fig.legend(handles=handles, loc='center',bbox_to_anchor=(.5,.892),ncol=5,frameon=False,
               fontsize=13,columnspacing=2.8)
    for i,(s,base,center,err) in enumerate(rows):
        col, row = i%3, i//3
        mid = .192 + col*.308
        top = .839 - row*.409
        fig.text(mid,top,f"{s['id']}   {s['name']}",ha='center',fontsize=15,weight='bold')
        fig.text(mid,top-.028,f"最大偏差     原版 {err[0]:.1f}   /   纠偏 {err[1]:.1f} mm",
                 ha='center',fontsize=12,color=muted)
        ax = fig.add_axes([mid-.135, top-.362, .270,.314])
        w,h = s['size']
        ax.set(xlim=(0,w),ylim=(0,h),aspect='equal',facecolor='#F7FAFC')
        ax.set_xticks(range(0,w+1,2))
        ax.set_yticks(range(0,h+1,2))
        ax.tick_params(length=0,pad=5,labelsize=9,colors=muted)
        ax.set_axisbelow(True)
        ax.grid(color='#DEE7EE',lw=.7)
        for spine in ax.spines.values():
            spine.set_color(wall)
            spine.set_linewidth(1.1)
        for l,b,r,t,_ in s['boxes']:
            ax.add_patch(Rectangle((l,b),r-l,t-b,fc=obstacle,ec=wall,lw=.8))
        ax.plot(*base.T,color=ochre,lw=4.1,ls=(0,(2,1.6)),alpha=.85,zorder=2)
        ax.plot(*center.T,color=teal,lw=2.0,zorder=3)
        for k,(x,y) in enumerate([s['start'],*s['points']]):
            ax.scatter(x,y,c=teal if k else ink,s=390 if k else 335,marker='o' if k else 's',
                       lw=1.5,edgecolors='white',zorder=5)
            ax.text(x,y,'起' if not k else str(k),fontsize=11,weight='bold',
                    color='white',ha='center',va='center',zorder=6)
    fig.text(.5,.018,'横纵坐标单位为米。轨迹取自仿真机身中心，每 20 ms 一点。最大偏差按机身中心至当前规划线段的距离计算。',
             ha='center',color=muted,fontsize=11)
    with output.open('xb') as f:
        fig.savefig(f,dpi=130,format='png')
    plt.close(fig)


if __name__ == '__main__':
    render(*map(Path,sys.argv[1:]))
