"""Plot archived t-before-action states and actual eligibility, never interpolate an approval."""
import sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE='#1564ae'
INK='#132d47'
PINE='#00866a'
RUST='#bb4b26'
GOLD='#d0861d'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':INK,
                   'axes.labelcolor':INK,'axes.edgecolor':'#cdd9e2','xtick.color':'#42617a',
                   'ytick.color':'#42617a','axes.spines.top':False,'axes.spines.right':False,
                   'axes.grid':True,'grid.color':'#e7eef2','axes.axisbelow':True,'axes.unicode_minus':False})


def load(path):
    log=json.loads((path/'review.json').read_text())
    with np.load(path/'trace.npz') as z:
        ob=z['observations']
        q=np.vstack((z['warm'][-1],z['plant'][:-1,:13]))
        v=np.linalg.norm(q[:,7:9],axis=1)
        return log,(ob[:,0]-log['start'])/1000.,v,ob,np.linalg.norm(z['requested'][:,:2],axis=1)


def draw(root,out):
    fig=plt.figure(figsize=(12,8.5))
    fig.subplots_adjust(left=.095,right=.96,top=.822,bottom=.115,hspace=.77)
    grid=fig.add_gridspec(3,1,height_ratios=[1,1.09,1])
    fig.text(.06,.945,'同一路线遇到三种情况，什么时候可以继续走？',weight='bold',size=20)
    fig.text(.06,.903,'P43 输送带交接站   /   SR9 动力学   /   横轴从横穿标记进入视野或实录接入时开始计时',size=11,color='#42617a')
    for i,(sub,key,title) in enumerate([('main','clean','A   标记横穿后离开'),('fault','second','B   等待期间再次占道'),('D','D','C   运动中接入本台双摄实录')]):
        log,t,v,ob,target=load(root/sub/f'P43_sr9_flat_{key}')
        ax=fig.add_subplot(grid[i])
        ax.set_title(title,loc='left',weight='bold',pad=10,size=13)
        ax.plot(t,target*1000,'--',color=BLUE,lw=1.55,label='上层请求速度')
        ax.plot(t,v*1000,color=INK,lw=2,label='仿真实际速度')
        ax.set_xlim(-.4,6.55)
        ax.set_ylim(-7,244)
        ax.set_ylabel('平动速度  mm/s')
        ax.set_xticks(np.arange(0,7))
        ax.axhline(10,color='#687d90',lw=.8,ls=':')
        for v0,color in [(ob[:,11]>0,RUST),(ob[:,10]==0,GOLD)]:
            ax.fill_between(t,0,1,where=v0,step='post',transform=ax.get_xaxis_transform(),color=color,alpha=.11)
        if i==0:ax.legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1.01,1.355))
        if log['restarts']:
            _,end,start=log['restarts'][0]
            a=(start-log['start'])/1000.
            b=(end-log['start'])/1000.
            ax.axvspan(a,b,color=PINE,alpha=.10)
            ax.axvline(b,color=PINE,lw=1.2)
            ax.text((a+b)/2,107,f'连续确认 {b-a:.2f} 秒',ha='center',color=PINE,weight='bold')
            ax.text(b-.06,195,f'{b:.2f} 秒恢复',ha='right',color=PINE,weight='bold')
            if i:
                ax.annotate('40 ms 再次占道，重新计时',xy=(3.44,13),xytext=(1.1,162),
                        arrowprops=dict(arrowstyle='->',color=RUST),color=RUST)
            else:ax.text(1.1,159,'横穿与短暂暗帧',ha='center',color=RUST)
        else:
            ax.fill_between([t[-1],6.55],0,1,transform=ax.get_xaxis_transform(),color='#eff3f6')
            ax.axvline(t[-1],color='#74889b',lw=1)
            ax.text(1.91,148,'保持复核，试次到此结束',weight='bold',color=RUST)
            ax.text(1.91,78,'首对交付图龄 1.496 秒，未再请求移动',color=INK)
    ax.set_xlabel('相对时间  /  秒')
    fig.text(.06,.025,'淡红与淡黄表示视觉或测距否决，淡绿为最后一次持续确认。底图灰色区域没有采样。三组都只在 MuJoCo 内运行。',size=10,color='#42617a')
    with out.open('xb') as f:fig.savefig(f,format='png',dpi=125)
    plt.close(fig)


if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
