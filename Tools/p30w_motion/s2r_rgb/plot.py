"""Numerical plots from the frozen evidence only."""
import json,csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .budget import fetch,completions,trace,MS


def run(root,target):
    c='#174982';t='#007D72';r='#BB4326';ink='#10283D';grey='#496077'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.unicode_minus':False,
         'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
         'axes.edgecolor':'#C5D1DA','xtick.color':grey,'ytick.color':grey,'text.color':ink})
    fig=plt.figure(figsize=(12.4,8.3),facecolor='white',dpi=135)
    fig.text(.063,.935,'P30W   /   双摄时效与仿真停车',fontsize=22,weight='bold')
    fig.text(.063,.888,'上图取主操作段开头，图龄从较早画面估算到仿真控制器读取的时间。下图用旧场同一段行人告警。',color=grey)
    ax=fig.add_axes([.087,.594,.86,.220])
    rows,_,cost=fetch(root,'current')
    a=[min(v['estimate_ns'] for v in x['views'].values()) for x in rows]
    v=[x['ready_ns'] for x in rows]
    q=completions([x['rx_ns'] for x in rows],cost)
    ax.axhspan(250,385,color='#FCEDE9')
    for rt,name,col in [(v,'完整 V10',c),(q,'独立首阶段',t)]:
        ts,age=trace(a,rt,v[0],v[0]+1600*MS,0)
        ax.plot((ts-v[0])/1e9,age,color=col,mec='white',ms=4,marker='o',lw=1.7,label=name)
    ax.set(xlim=(0,1.58),ylim=(140,385),yticks=[150,200,250,300,350])
    ax.axhline(250,color=r,lw=1.35,ls='--',label='试验上限 250 ms')
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.01),frameon=False,ncol=3,fontsize=11,borderaxespad=0)
    ax.text(0,1.08,'每 20 ms 读取时的图龄（ms）',weight='bold',transform=ax.transAxes)
    ax.grid(axis='y',lw=.4,alpha=.38)
    ax.set_xlabel('距首对 V10 结果输出（s）',color=grey,labelpad=6)
    ax=fig.add_axes([.087,.172,.37,.24])
    data=list(csv.DictReader((root/'停车核对/逐场核对.csv').open(encoding='utf-8-sig')))
    for j,(case,label,col) in enumerate([('person_poll','200 ms 轮询',c),('person_fast','20 ms 检查',t)]):
        values=[float(v['from_frame_m'])*100 for v in data if v['case']==case]
        ax.barh(j,max(values),color=col,height=.34)
        ax.text(.24,j,label,va='center',color='white',fontsize=12)
        ax.text(max(values)+.18,j,'%.2f'%max(values),va='center',color=col,weight='bold')
    ax.set(xlim=(0,9.35),ylim=(-.5,1.55),yticks=[],xticks=[0,2,4,6,8])
    ax.text(0,1.11,'从告警画面起的最大位移（cm）',weight='bold',transform=ax.transAxes)
    ax.set_xlabel('36 图取最大值',color=grey,labelpad=6)
    ax=fig.add_axes([.565,.172,.38,.24])
    data=json.loads((root/'摩擦对照/summary.json').read_text())
    for i,(k,v) in enumerate(data.items()):
        a,b=np.array(v['ranges']['sustained_ms'])/1000
        col=r if i==0 else t
        ax.plot([i,i],[a,b],color=col,lw=9,solid_capstyle='round')
        ax.text(i,b+.072,'%.2f'%b,ha='center',color=col,weight='bold')
    ax.set(xlim=(-.48,3.5),ylim=(1.18,2.06),yticks=[1.2,1.4,1.6,1.8,2.0],xticks=range(4))
    ax.set_xticklabels(list(data))
    ax.text(0,1.11,'从请求到持续停稳的时间范围（s）',weight='bold',transform=ax.transAxes)
    ax.set_xlabel('轮地切向摩擦系数',color=grey,labelpad=6)
    ax.grid(axis='y',alpha=.32,lw=.5)
    fig.text(.063,.042,'固定录像回放  /  仅行人停车提示 + 仿真净空  /  各图复用同一告警  /  距离与停稳时间仅适用于本次 MuJoCo 仿真',color=grey,fontsize=11)
    with target.open('xb') as f:fig.savefig(f,format='png')
    plt.close(fig)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
