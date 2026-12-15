"""Static numeric audit plots on observed command slots."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11})
ink='#16314b'
orange='#c85927'
teal='#008177'
purple='#6d52ac'


def read(f):
    return list(csv.DictReader(f.open(encoding='utf-8-sig')))


def run(path,dest):
    stop=read(path/'stages.csv')
    pulse=read(path/'pulse.csv')
    fig,axes=plt.subplots(2,2,figsize=(13.4,8.1),layout='constrained')
    ax=axes[0,0]
    for k,name,color in [('L','左转',teal),('R','右转',orange)]:
        q=[next(float(r['wheel']) for r in stop if r['stage']==k+'_'+x and r['group']=='2'
                and r['method']=='slot_hold') for x in ('start','early','mid','late','ease','release')]
        ax.plot(range(6),q,'o-',color=color,label=name,lw=2)
    ax.set_xticks(range(6),['0–2 s','2–4 s','4–7 s','后段','松杆前','松杆后'])
    ax.set_ylabel('四轮速度目标 RMSE  (rad/s)')
    ax.set_title('01   次组自主仿真，误差随转向阶段变化',loc='left')
    ax.legend(frameon=False,loc='upper right')
    ax=axes[0,1]
    for k,name,color,x in [('L','左转',teal,-.18),('R','右转',orange,.18)]:
        r=next(r for r in stop if r['stage']==k+'_steady' and r['group']=='2' and r['method']=='slot_hold')
        bars=ax.bar(np.arange(4)+x,[float(r[z]) for z in ('left','right','front','rear')],width=.34,label=name,color=color)
        ax.bar_label(bars,fmt='%.2f',fontsize=9)
    ax.set_xticks(range(4),['左轮','右轮','前轮','后轮'])
    ax.set_ylim(0,4.65)
    ax.set_ylabel('轮速目标 RMSE  (rad/s)')
    ax.set_title('02   次组稳定段，绝对误差随方向换侧',loc='left')
    ax=axes[1,0]
    for k,title,color in [('imu','惯导',purple),('legs','腿轴反馈',teal),('wheels','轮轴反馈',ink),('action','上一动作',orange)]:
        ks=[0,1,4,5,10,25,50]
        vals=[np.median([float(z['wheels']) for z in pulse if z['channel']==k and int(z['step'])==s]) for s in ks]
        ax.semilogy(np.array(ks)*20,vals,'o-',lw=2,label=title,color=color,ms=4)
    ax.legend(frameon=False,loc='lower left')
    ax.set_title('03   单拍置换后恢复实测反馈，差异逐渐减小',loc='left')
    ax.set_xlabel('置换后时间  (ms)，12 个时点的中位数')
    ax.set_ylabel('四轮目标差的均方根  (rad/s)')
    ax=axes[1,1]
    z=dict(np.load(path/'pair2.npz'))
    sel=z['stage']=='L_late'
    t=(z['t_ns'][sel]-z['t_ns'][sel][0])/1e9
    for k,name,color,style in [('actual','实机记录',ink,'-'),('corrected','条件单步',teal,'--'),('slot_hold','自主仿真',orange,'-')]:
        ax.plot(t,z[k][sel,15,1],style,lw=2.8 if k=='actual' else 1.7,color=color,label=name)
    ax.set_xlabel('进入左转后段的时间  (s)')
    ax.set_ylabel('右后轮速度目标  (rad/s)')
    ax.set_title('04   次组左转后段，同一名义拍的目标轨迹',loc='left')
    ax.legend(frameon=False,ncol=3,loc='lower left',fontsize=10)
    ax.margins(y=.22)
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.24)
        ax.spines[['top','right']].set_visible(False)
        ax.title.set_color(ink)
    fig.suptitle('P30W 原厂转向指令对照    |    同场离线诊断，非独立实机验证',fontsize=17,color=ink)
    with dest.open('xb') as f:
        fig.savefig(f,dpi=118,format='png')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
