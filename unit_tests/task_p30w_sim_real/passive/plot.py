"""Show the A3 release and development response brackets, in the same time base."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
lag=root/'髋轴响应'
folders={'support':root,'both_lag':lag,'both':root/'约束灵敏度','factory':root}
def get(k,p):
    return json.loads((folders[p]/(k+'-'+p+'.json')).read_bytes())

ink='#143247'
amber='#BB5B26'
teal='#047B74'
muted='#506477'
grid='#DFE6EC'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
    'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#bdcad5','font.size':10.5})
fig=plt.figure(figsize=(13.1,8.25),facecolor='white')
gs=fig.add_gridspec(2,2,left=.086,right=.972,top=.813,bottom=.16,wspace=.26,hspace=.57)
a=fig.add_subplot(gs[0,0])
b=fig.add_subplot(gs[0,1])
c=fig.add_subplot(gs[1,0])
d=fig.add_subplot(gs[1,1])
fig.text(.05,.932,'P30W    |    卸力后，右前小腿的偏差缩小，左后髋仍然过快',color=ink,size=19,weight='bold')
fig.text(.052,.88,'上排为 A3 整段回放的局部放大，零点取 12 个腿轴同时撤去位置刚度的指令时刻',color=muted,size=11)
for side,p,label,col,style in [('real','support','实测',ink,'-'),('sim','support','原支撑模型',amber,'--'),('sim','both_lag','新候选',teal,'-')]:
    meta=get('A3',p)
    with np.load(folders[p]/meta['curve']) as v:
        t=(v['state_ns']-(meta['release_ns']-meta['anchor_ns']))/1e6
        for ax,idx in [(a,8),(b,3)]:
            ax.plot(t,v[side+'_q'][:,idx],color=col,lw=2 if side=='real' else 1.65,ls=style,label=label)
for ax,name,yrange in [(a,'右前小腿位置',(-2.705,-2.475)),(b,'左后髋位置',(-.36,.02))]:
    ax.set_title(name,loc='left',color=ink,pad=11,weight='bold')
    ax.set(xlim=(-25,450),ylim=yrange,xlabel='距卸力指令 (ms)',ylabel='关节角 (rad)')
    ax.axvline(0,lw=1,c='#95a4b4')
    ax.axvline(300,lw=1,c='#95a4b4',ls=':')
fig.legend(*a.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.92),ncol=3,frameon=False)
c.set_title('四髋速度越阈的时差区间',loc='left',color=ink,pad=11,weight='bold')
c.axvspan(-4,4,color='#e2f1eb')
c.axvline(0,color='#77928e',lw=1)
for j,(p,tag,col) in enumerate([('both','未加延迟',amber),('both_lag','加 4 ms',teal)]):
    for i,k in enumerate(['A1','A2','A3']):
        hips=[x['pair'] for x in get(k,p)['edges']['release']['joints'] if x['joint'].endswith('_hip_joint')]
        if len(hips)!=4 or not all(x==hips[0] for x in hips):
            raise ValueError("hip brackets no longer identical")
        pair=hips[0]
        lo,hi=pair['bracket_ms']
        y=2-i+(.13 if j==0 else -.13)
        c.plot([lo,hi],[y,y],c=col,lw=2)
        c.scatter(pair['real_minus_sim_ms'],y,c=col,s=30,zorder=5,label=tag if i==0 else None)
c.set(xticks=np.arange(-4,9,2),xlim=(-4.25,8.25),yticks=[0,1,2],yticklabels=['A3','A2','A1'],
      ylim=(-.45,2.45),xlabel='实机减仿真 (ms)    ·    绿色为 ±4 ms 范围')
c.legend(loc='upper right',bbox_to_anchor=(1.02,1.19),ncol=2,frameon=False,fontsize=9)
d.set_title('卸力后 300 ms 内的轴误差',loc='left',color=ink,pad=11,weight='bold')
summary=json.loads((root/'summary.json').read_bytes())['phases']['release']
for idx,(p,col) in enumerate([('support',amber),('both_lag',teal)]):
    values=np.array(summary[p]['max_by_leg']).reshape(4,3).max(axis=0)
    x=np.arange(3)+(idx-.5)*.32
    d.bar(x,values,color=col,width=.30)
    for pos,n in zip(x,values):
        d.text(pos,n+.0025,f'{n:.4f}',ha='center',color=col,fontsize=9.5)
d.set(ylim=(0,.113),ylabel='最差单轴 RMSE (rad)',xticks=[0,1,2],xticklabels=['髋','大腿','小腿'])
d.set_xlabel('三组同场回归    ·    橙色为原支撑模型，绿色为新候选')
for ax in [a,b,c,d]:
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.7,color=grid)
fig.text(.052,.046,'新候选在仿真中为大小腿加入干摩擦，并给四髋输入加 4 ms 等效延迟。每组四髋越阈采样帧相同。仅作同场回归，转向仍未通过。',color=muted,size=10)
fig.savefig(root/'卸力与髋轴对照.png',dpi=136)
