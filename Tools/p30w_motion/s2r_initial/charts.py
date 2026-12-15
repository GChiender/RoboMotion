"""Chart the distinct conditional and autonomous endpoints."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def run(d,out):
    if out.exists():raise FileExistsError(out)
    b=read(d/'有界自主/复验.csv')
    p=read(d/'复验/轨迹.csv')
    a=read(d/'双向复验/对照.csv')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.unicode_minus':False,
                         'text.color':'#182d48','axes.labelcolor':'#182d48','axes.titlecolor':'#182d48',
                         'xtick.color':'#334964','ytick.color':'#334964'})
    colors=['#526881','#d76a2b','#078979']
    fig,ax=plt.subplots(2,2,figsize=(12.5,8.1))
    fig.subplots_adjust(left=.075,right=.975,top=.81,bottom=.14,hspace=.60,wspace=.19)
    fig.text(.048,.925,'P30W   /   同一段指令，起点改变会影响预测',weight='bold',size=19)
    fig.text(.05,.877,'板端时钟  ·  MuJoCo 与原机策略  ·  D1 用于拟合，D2 为同场另一组，C 为另一场中止的慢转记录',size=11)
    for axis in ax.flat:
        axis.set_axisbelow(True)
        for side in axis.spines.values():side.set_visible(False)
        axis.tick_params(length=0,pad=6)
        axis.grid(axis='y',c='#dce5ee',lw=.7)
    for side,axis in enumerate(ax[0]):
        name=['D2L','D2R'][side]
        axis.set_title(['A   左转，给一次实测初态','B   右转，给一次实测初态'][side],loc='left',pad=11,weight='bold')
        for data,model,color in [(p,'tuned',colors[0]),(a,'full',colors[1])]:
            rows=sorted((int(r['age']),float(r['wheel'])) for r in data
                    if r['segment']==name and r['horizon']=='long' and r['model']==model)
            assert len(rows)==12
            x,y=np.asarray(rows).T
            axis.plot(x/1000,y,'o-',color=color,lw=2,ms=4)
            axis.text(2.01,y[6]+.12,'%.2f'%y[6],color=color,weight='bold')
        axis.set(ylim=(0,3.45),xticks=np.arange(.8,3.1,.4),xlabel='起转后给初态的时刻（s）',ylabel='四轮速度 RMSE（rad/s）')
        axis.axhline(.15,color='#818996',ls='--',lw=.9)
        axis.axvline(2,color='#999999',lw=.65,ls=':')
    tags=['D1','D2','CL3','CR2']
    for axis,key,title,label in zip(ax[1],['wheel','yaw'],['C   从静止自主起转，四轮速度','D   从静止自主起转，相对航向'],
                                    ['RMSE（rad/s）','RMSE（°）']):
        axis.set_title(title,loc='left',pad=11,weight='bold')
        for i,variant in enumerate(['baseline','asymmetric','candidate']):
            values=[float(next(r[key] for r in b if r['source']==n and r['history']=='reset' and r['tag']==variant)) for n in tags]
            bars=axis.bar(np.arange(4)+.25*(i-1),values,width=.23,color=colors[i])
            axis.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
        axis.set(xticks=np.arange(4),xticklabels=tags,ylabel=label,ylim=(0,4.5 if key=='wheel' else 7))
    names=['原参数 SR9','按运动中初态拟合','按自主起转拟合（有界）']
    fig.legend(handles=[Line2D([],[],color=c,lw=4,label=n) for c,n in zip(colors,names)],loc='lower center',
                bbox_to_anchor=(.5,.052),ncol=3,frameon=False)
    fig.text(.5,.028,'上排仅从截点后评分，到该方向结束前 1 秒。虚线为 0.15 rad/s 逐轮参考线。下排按整段评分，航向以插值 IMU 为准。',ha='center',size=9)
    fig.savefig(out,dpi=134)
    plt.close(fig)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
