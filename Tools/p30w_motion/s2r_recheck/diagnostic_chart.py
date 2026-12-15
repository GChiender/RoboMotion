"""Render holdover results, real vs. simulated traces, and eligibility from audited CSV files."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def run(o,out):
    navy='#1D344B'
    green='#00796E'
    amber='#BC5528'
    gray='#899CAD'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':navy,
        'axes.edgecolor':'#D1DCE3','axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,
        'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13.1,8.7),dpi=108)
    fig.subplots_adjust(top=.813,bottom=.132,left=.073,right=.966,wspace=.21,hspace=.57)
    fig.text(.073,.936,'P30W    /    运动对照与巡检复核',fontsize=21,weight='bold')
    fig.text(.073,.89,'上排为同一段实机指令的两版仿真。下排为同刻横穿试验和本场双摄原始 JPEG 的实速回放。')
    for ax in axes.flat:
        ax.grid(axis='y',color='#E6ECF0')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    for i,(n,quantity,title) in enumerate([('D27','q','D27 坐下    /    左前髋位置（rad）'),
                                     ('C184','yaw','C184 坐下    /    相对航向（°）')]):
        ax=axes[0,i]
        with np.load(out/'角速度复核'/(n+'.npz')) as z:
            t=z['state_ns' if i==0 else 't_ns']*1e-9
            for prefix,color,label in [('start_',gray,'原仿真'),('best_',green,'轮阻力候选'),('',navy,'实机')]:
                val=z[prefix+quantity]
                if not i:val=val[:,0]
                ax.plot(t,val,lw=1.8 if prefix else 1.4,label=label,color=color,ls='--' if prefix=='start_' else '-')
            ax.set_xlim(0,float(z['release_ns'])*1e-9)
        ax.set_title(title,loc='left',fontweight='bold',pad=13)
        ax.set_xlabel('距坐下指令开始（秒）')
        ax.legend(ncol=3,loc='upper center' if not i else 'center right',frameon=False,fontsize=9)
    ax=axes[1,0]
    cases=read(o/'视觉/同刻横穿01/核验/逐对.csv')
    sets=['up2','up_band','down2','down_band']
    styles={'保持通过':('#CCEBE0','保持'),'新增通过':('#00796E','新增'),'退化':('#B64729','退化'),
            '仍失败':('#F7DACA','未过'),'不可比':('#E4EBF0','不可比')}
    ax.grid(False)
    ax.set_title('固定横穿时刻与路线    /    调速前后变化',loc='left',fontweight='bold',pad=13)
    for row in cases:
        x=int(row['layout'][1:])-39
        y=sets.index(row['terrain'])
        c,label=styles[row['change']]
        ax.add_patch(plt.Rectangle((x-.485,y-.478),.97,.956,color=c,ec='none'))
        ax.text(x,y,label,va='center',ha='center',color='white' if label in ['新增','退化'] else navy)
    ax.set_xticks(range(4),['P39','P40','P41','P42'])
    ax.set_yticks(range(4),['+2° 均匀','+2° 跨带','−2° 均匀','−2° 跨带'])
    ax.set_xlim(-.5,3.5)
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel('P40 四组未达到原触发速度')
    ax=axes[1,1]
    rows=read(o/'视觉/实速回放01/空档.csv')
    for stage,c,lab in [('first',gray,'首阶段告警'),('full',amber,'完整识别')]:
        x=np.array([int(r['uncovered_ns'])*1e-6 for r in rows if r['stage']==stage and r['mode']=='async'])
        assert len(x)==575
        ax.hist(x,bins=np.arange(0,106,5),color=c,alpha=.85,label=lab+'   中位 %.1f ms'%np.median(x))
    ax.set_title('异步双摄    /    上一对过期至下一对送达',loc='left',fontweight='bold',pad=13)
    ax.set_xlabel('空档长度（ms）')
    ax.set_ylabel('次数')
    ax.legend(frameon=False,fontsize=9,loc='upper left')
    ax.set_ylim(0,ax.get_ylim()[1]*1.36)
    fig.text(.073,.035,'候选只做历史回归。C184 的偏航误差未计入原有倾角判据。下坡跨低摩擦带仍有退化。首阶段结果仅用于追加告警。',fontsize=10)
    with (out/'复核图.png').open('xb') as f:fig.savefig(f,format='png')
    plt.close(fig)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
