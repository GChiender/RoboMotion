"""Plot offline crossover and limits from immutable records."""
import sqlite3,sys
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt


def run(out,db):
    ink='#17364e';teal='#08776d';light='#8da5b4';amber='#bf522a'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':ink,
       'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,
       'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#c5d3da'})
    fig,grid=plt.subplots(2,2,figsize=(13.5,8.7),dpi=110)
    fig.subplots_adjust(top=.82,left=.08,right=.965,wspace=.22,hspace=.64,bottom=.15)
    fig.text(.065,.932,'P30W    /    轮轴响应与整机巡检',size=19,weight='bold')
    fig.text(.065,.881,'同一组 MIT 在短窗和持续回放中的表现不同。制动对照采用同一横穿时刻、路径和验收条件。',size=11)
    for a in grid.flat:
        a.set_axisbelow(True);a.grid(axis='y',color='#e2ebef')
        a.tick_params(length=0,pad=5)
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    def title(ax,s):ax.set_title(s,loc='left',size=11,pad=15,fontweight='bold')
    ax=grid[0,0];title(ax,'第二组左转    /    第一个 200 ms 窗口的右后轮速  (rad/s)')
    with np.load(out/'转向输入/D2L.npz') as f:
        v=f['state'][1:101,15,1]
        t=(f['t'][1:101]-f['t'][0])/1e6
    ax.plot(t,v,label='实测',color=ink,lw=2.1)
    for k,color,style,label in [('stock',light,'--','原模型'),('fit1',teal,'-','轮轴候选')]:
        with np.load(out/'短程对照'/('D2L_zero_'+k+'.npz')) as f:
            ax.plot(t,v+f['q_or_v_error'][:100,15],style,c=color,label=label,lw=1.8)
    ax.set_xlabel('距窗口起点 (ms)');ax.legend(frameon=False,ncol=3,fontsize=9)
    ax=grid[0,1];title(ax,'第二组    /    按载荷代理分组的 32 ms 轮速 RMSE  (rad/s)')
    for i,(k,label,color) in enumerate([('original','原模型',light),('wheel','轮轴候选',teal)]):
        bars=[]
        for mode in [-1,1]:
            bars.append(c.execute('select avg(mse) from support where source like ? and mode=? and key=?',('D2%',mode,k)).fetchone()[0]**.5)
        pos=np.arange(2)*1.+(i-.5)*.32
        ax.bar(pos,bars,width=.3,color=color,label=label)
        for a,h in zip(pos,bars):ax.text(a,h+.035,'%.3f'%h,ha='center',size=10)
    ax.set_ylim(0,1.6);ax.set_xticks([0,1],['低载代理 · 272 窗','高载代理 · 410 窗'])
    ax.legend(ncol=2,frameon=False,loc='upper right')
    ax=grid[1,0];title(ax,'连续回放    /    左转开始至模拟 IMU 倾角超过 45°  (s)')
    names=['D1','D2']
    for i,(k,label,color) in enumerate([('original','原模型',light),('wheel','轮轴候选',teal),('duration','按时长选参',amber)]):
        ticks=np.arange(2)+.25*(i-1)
        vals=[c.execute('select tip_s from roll where key=? and name=?',(k,n)).fetchone()[0] for n in names]
        ax.bar(ticks,vals,width=.23,label=label,color=color)
        for a,h in zip(ticks,vals):ax.text(a,h+.18,'%.2f'%h,ha='center',size=9)
    ax.set_xticks([0,1],['第 1 组 · 选参','第 2 组 · 同场复核']);ax.set_ylim(0,11.9)
    ax.legend(frameon=False,ncol=3,fontsize=9,loc='upper left')
    ax=grid[1,1];title(ax,'±2° 坡面    /    P39–42 每档通过圈数（共 16 圈）')
    for i,(k,label,color) in enumerate([('sr9','原模型',light),('fit1','轮轴候选',teal)]):
        x=np.arange(3)+.32*(i-.5)
        a=c.execute("select kd,sum(ok),count(*) from grade where plant=? and setting like '%v200%' and scene>='P39' and abs(slope)=2 group by kd order by kd",(k,)).fetchall()
        assert [r[2] for r in a]==[16,16,16]
        y=[r[1] for r in a];ax.bar(x,y,.29,label=label,color=color)
        for a,h in zip(x,y):ax.text(a,h+.4,str(h),ha='center',size=10)
    ax.set_xticks(range(3),['Kd 5','Kd 6','Kd 12']);ax.set_ylim(0,21.8);ax.set_yticks([0,4,8,12,16])
    ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=9)
    fig.text(.064,.046,'参数仅供离线比较。按时长选参会使旧场 4 段低速转向中 3 段新增失稳。自主闭环保持平衡，16 轴误差仍未达标。',fontsize=10)
    with (out/'结果对照.png').open('xb') as f:fig.savefig(f,format='png')
    plt.close(fig)
    c.close()


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
