"""Render original board timestamps only."""
from pathlib import Path
import sys
import numpy as np


def match(t,sub):
    j=t.searchsorted(sub)
    if np.max(j)>=len(t) or not np.array_equal(t[j],sub):raise ValueError('timestamp')
    return j


def draw(folder,file):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11})
    fig,ax=plt.subplots(2,2,figsize=(14,7.8))
    fig.subplots_adjust(left=.065,right=.98,bottom=.13,top=.77,wspace=.16,hspace=.42)
    ink='#152940';orange='#C55329';green='#008579'
    fig.text(.066,.924,'P30W  |  D2 转向时的左前轮速度',fontsize=22,color=ink,weight='bold')
    fig.text(.067,.862,'同一板端时间轴   ·   上排只给仿真转向指令   ·   下排先用四轮反馈估计一次相位，随后只按模板外推',color=ink,fontsize=13)
    raw=dict(np.load(folder/'闭环/D2_sr9.npz'))
    for col,k in enumerate(('L','R')):
        sub=dict(np.load(folder/'历史预测'/('D2'+k+'.npz')))
        z=match(raw['board'],sub['t'])
        t=(sub['t']-sub['start'])*1.e-9
        np.testing.assert_array_equal(raw['actual'][z],sub['actual'])
        side='左转' if k=='L' else '右转'
        for row,name,val,color in [(0,'SR9 自由闭环',raw['predict'][z],orange),(1,'历史条件预测',sub['seed'],green)]:
            p=ax[row,col]
            err=np.sqrt(np.mean((val[:,3]-sub['actual'][:,3])**2))
            p.plot(t,sub['actual'][:,3],lw=1.8,color=ink)
            p.plot(t,val[:,3],lw=1.35,color=color)
            p.set_title(side+'    '+name+'    RMSE %.2f rad/s'%err,loc='left',color=color,pad=7)
            p.set_xlim(2,9.08)
            p.grid(axis='y',alpha=.23)
            p.spines[['top','right','left']].set_visible(False)
            p.spines['bottom'].set_color('#acb7c0')
            p.tick_params(length=0,pad=5,colors=ink)
            if col==0:p.set_ylabel('轮速 (rad/s)',color=ink)
        a,b=ax[0,col].get_ylim()
        c,d=ax[1,col].get_ylim()
        for p in ax[:,col]:p.set_ylim(min(a,c),max(b,d))
    fig.text(.066,.036,'深蓝为实测。横轴为转向指令开始后的秒数。仅展示未参与当前相位估计的后续时段。',color=ink,fontsize=12)
    with file.open('xb') as f:fig.savefig(f,dpi=125,format='png')
    plt.close(fig)


if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
