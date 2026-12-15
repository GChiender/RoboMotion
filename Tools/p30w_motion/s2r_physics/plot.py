"""Visual comparison of the two second-pair starts, showing the failure boundary."""
import csv,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D

def draw(base):
    font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.edgecolor':'#a1b3bd','font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(12,6.2),gridspec_kw={'height_ratios':[1,1.15]})
    keys=['factory','ref_mu0.70_drag1.00_lag0','ref_mu0.50_drag0.00_lag5']
    colors=['#b34a16','#797e9e','#177e78','#151f2e']
    for j,(root,title) in enumerate([(base,'先左转，再右转 · 连续回放开头'),(base/'right_only','单看右转 · 从实测初态另起')]):
        top,bot=axes[:,j]
        for k,n in enumerate(keys):
            with np.load(root/'reports'/('holdout_'+n+'.npz')) as z:
                t=(z['tu']-z['gates'][0,0])*1e-9
                first=(t>=0)&(t<=1.01)
                top.plot(t[first],(z['sim_yaw']-z['yaw'])[first],lw=1.6,c=colors[k])
                if k==0:bot.plot(t,z['real_tilt_deg'],lw=1.6,c=colors[-1])
                b=z['tilt_deg']
                bot.plot(t,b,lw=1.6,c=colors[k])
                f=np.flatnonzero(b>45)[0]
                bot.scatter(t[f],45,color=colors[k],s=38,zorder=5)
        top.set_title(title,loc='left',pad=10,weight='bold')
        top.set(xlim=(0,1),xlabel='距指令开始（秒）')
        top.axhspan(-1,1,color='#779cad',alpha=.16,zorder=0)
        bot.set(xlim=(0,5),ylim=(-4,93),xlabel='距指令开始（秒）',yticks=(0,15,30,45,60,75,90))
        bot.axhline(45,lw=.9,color='#8c8f91',ls='--')
        for ax in (top,bot):ax.grid(axis='y',alpha=.18)
        if j==0:
            top.set_ylabel('偏航误差（度）')
            bot.set_ylabel('绝对倾角（度）')
    fig.text(.055,.955,'P30W  |  同场第二组留出',ha='left',weight='bold',size=16)
    fig.legend([Line2D([0],[0],color=c,lw=2.5) for c in colors],['原厂','历史参数','诊断候选','实机倾角'],loc='upper right',
               bbox_to_anchor=(.977,.997),frameon=False,ncol=4)
    fig.subplots_adjust(left=.075,right=.97,top=.848,bottom=.132,wspace=.17,hspace=.53)
    fig.text(.055,.022,'上排阴影表示 ±1°。下排圆点标记倾角首次超过 45°。两列复用同一场实录，右列单独起算，未用于重新拟合。',color='#495957')
    fig.savefig(base/'对照.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    draw(Path(os.environ.get('P30W_REPLAY_OUTPUT','/home/operator/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/物理回放'))/'v1')
