"""Plot A2 on the native state grid, with no phase or time correction."""
import sys
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP'],'font.size':11,'axes.unicode_minus':False,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#b6c6d0',
                     'axes.labelcolor':'#465869','xtick.color':'#465869','ytick.color':'#465869',
                     'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlecolor':'#142e46'})
fig,axes=plt.subplots(2,2,figsize=(13,8))
fig.subplots_adjust(left=.085,right=.977,top=.79,bottom=.127,hspace=.53,wspace=.23)
fig.text(.043,.939,'P30W    /    坐下卸力后的两段运动',weight='bold',fontsize=20,color='#14324a')
fig.text(.043,.892,'A2  ·  按关节反馈原始时间戳采样    /    0 ms 为 MIT 撤去位置刚度    /    三条曲线未做时间平移',fontsize=11,color='#526a7a')
panels=[('左前小腿  ·  最初 40 ms 的微动','角速度 (rad/s)',0,40),
        ('左前小腿  ·  后续位移','相对卸力前的位置变化 (mrad)',0,150),
        ('左后髋  ·  减速与回弹','位置 (rad)',220,460),
        ('右后髋  ·  同期对照','位置 (rad)',220,460)]
for ax,(title,unit,x,y) in zip(axes.flat,panels):
    ax.set_title(title,pad=11)
    ax.set_ylabel(unit)
    ax.set_xlim(x,y)
    ax.grid(axis='y',color='#dce4eb',linewidth=.8)
    ax.set_xlabel('卸力后时间 (ms)')
    ax.set_axisbelow(True)
for ax,value,text in [(axes[0,0],-.02,'−0.02 rad/s'),(axes[0,1],-1.5,'−1.5 mrad')]:
    ax.axhline(value,color='#8193a2',lw=1,ls=':')
    ax.text(.985,value,text,ha='right',va='bottom',fontsize=9,color='#5d7185',transform=ax.get_yaxis_transform())
for tag,label,sub,col,line in [('sr8','实机反馈','real','#182f46','-'),('sr8','SR8 基线','sim','#d58a25','--'),
                               ('ref_j','SR9 四髋参考角与惯量','sim','#008780','-')]:
    folder=root if tag=='sr8' else root/'补充'
    ix=json.loads((folder/'index.json').read_bytes())
    rec=folder/'curves'/('A2-'+tag+'.json')
    assert hashlib.sha256(rec.read_bytes()).hexdigest()==ix['table']['A2'][tag]
    r=json.loads(rec.read_bytes())
    path=rec.with_suffix('.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    with np.load(path,allow_pickle=False) as v:
        t=(v['state_ns']-(r['release_ns']-r['anchor_ns']))/1e6
        q=v[sub+'_q']
        y=q[:,2]
        dq=v[sub+'_fl_dq']
        vals=[dq,1000*(y-np.median(y[(t>=-30)&(t<0)])),q[:,3],q[:,9]]
        for ax,(_,_,a,b),yy in zip(axes.flat,panels,vals):
            i=(t>=a-1)&(t<=b+1)
            ax.plot(t[i],yy[i],line,label=label,c=col,lw=2,marker='o' if sub=='real' and a==0 else None,
                    markersize=3 if b==40 else 2,zorder=3 if sub=='real' else 2)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.038,.851),
           ncol=3,frameon=False,fontsize=11,handlelength=3.)
fig.text(.043,.028,'两套模型都漏掉了早期微动，左上图的两条仿真线接近重合。位移相对卸力前 30 ms 中位值。本图展示同场三组动作中的第 2 组。',fontsize=10,color='#4d6376')
fig.savefig(root/'卸力分段对照.png',dpi=125)
