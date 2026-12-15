"""Plot precomputed board-time forecasts. Each point uses the same set of windows."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def draw(src,dest):
    with (src/'短期预测/分段.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':'#17324a','axes.labelcolor':'#17324a','xtick.color':'#42566c','ytick.color':'#42566c'})
    fig,ax=plt.subplots(2,3,figsize=(12,6.5))
    fig.subplots_adjust(left=.083,right=.97,bottom=.16,top=.73,wspace=.28,hspace=.39)
    fig.text(.032,.925,'P30W    /    转向中，仿真能预测多远？',weight='bold',fontsize=20)
    fig.text(.033,.868,'本台历史复验    ·    每个截点重置一次，再由原厂策略推进 200 ms    ·    各列纵轴刻度不同',color='#456482')
    for col,(name,label) in enumerate([('D2','手动长转'),('CL3','低速左转'),('CR2','低速右转')]):
        for i,(key,unit,threshold) in enumerate([('wheel','轮速  ·  rad/s',.15),('leg','腿角  ·  rad',.02)]):
            a=ax[i,col]
            for mode,title,c in [('constant','维持原值','#657789'),('asym','分侧参数','#cf7727'),('sr9','原基线 SR9','#007c7c')]:
                data=[r for r in rows if r['source']==name and r['mode']==mode]
                xs=[int(r['horizon_ms']) for r in data]
                if xs!=list(range(20,201,20)):raise ValueError(name)
                a.plot(xs,[float(r[key]) for r in data],label=title,color=c,lw=2,marker='o',ms=3.5)
            if not i:a.set_title('%s  %s    /    %s 窗'%(name,label,data[0]['windows']),size=12,weight='bold',pad=9)
            a.axhline(threshold,lw=1.3,ls='--',c='#ab3e5c',label='单轴筛查线')
            if col==0:a.set_ylabel(unit,labelpad=7)
            a.yaxis.set_major_locator(MaxNLocator(5))
            a.set_ylim(bottom=0)
            a.set_xticks([20,60,100,140,200])
            a.tick_params(length=0,labelsize=10,pad=5)
            for s in a.spines.values():s.set_visible(False)
            a.grid(axis='y',color='#dce6ed');a.set_axisbelow(True)
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.024,.854),ncol=4,frameon=False)
    fig.text(.526,.075,'预测时长  /  ms',ha='center')
    fig.text(.033,.02,'曲线为各组关节和各窗的均方根误差。是否达标需看每个轴。旧 C 段为中止记录，D2 与开发段 D1 同场。',size=10,color='#456482')
    with dest.open('xb') as f:fig.savefig(f,format='png',dpi=125)
    plt.close(fig)

if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
