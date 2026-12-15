"""Plot the four same-session development turns. No sensors, network or recording."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

CASES=('原地右转60度_001','原地右转60度_002','原地左转60度_002','原地左转60度_003')
LABELS=('右转  001','右转  002','左转  002','左转  003')
INK='#152E45'
MUTED='#506780'
GRID='#DCE5EB'
AMBER='#C56516'
TEAL='#007C75'
CUT='#7F6598'
SERIES=(('real',INK,'-',2.1),('open',AMBER,(0,(4,2)),1.6),('sim',TEAL,'-',1.75))
STYLE={'font.sans-serif':['Noto Sans CJK JP'],'font.size':10,'axes.unicode_minus':False,
       'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#C0CFDA',
       'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
       'svg.hashsalt':'P30W-SR11','path.simplify':False}


def relative(ns,y,zero):
    if (len(ns)<3 or y.shape!=ns.shape or not np.isfinite(y).all() or
            not ns[0]<zero<ns[-1] or np.diff(ns).min()<=0 or np.diff(ns).max()>10_000_000):
        raise ValueError('invalid native IMU interval or zero timestamp')
    return y-np.interp(0,ns-zero,y)


def sample(path):
    with np.load(path,allow_pickle=False) as data:
        ns=data['imu_ns']
        zero=data['zero_ns']
        if (ns.ndim!=1 or ns.dtype!=np.int64 or ns[0]!=0 or zero.size!=1 or
                zero.dtype.kind not in 'iu'):
            raise ValueError('expected ns relative to IMU anchor')
        zero=int(zero.item())
        t=ns/1e9
        after=(ns-zero)/1e9
        mask=after>0
        rows=[]
        for key,_,_,_ in SERIES:
            y=data[key+'_yaw']
            tilt=data[key+'_tilt']
            if tilt.shape!=ns.shape or not np.isfinite(tilt).all():
                raise ValueError('tilt shape or values')
            delta=relative(ns,y,zero)
            rows.append((y,np.r_[0.,delta[mask]],tilt-data['real_tilt']))
    return t,np.r_[0.,after[mask]],zero/1e9,rows


def draw(cases):
    fig=plt.figure(figsize=(16,10.7),facecolor='white')
    fig.text(.03,.941,'P30W    /    原地转向的实机与仿真对照',color=INK,fontsize=21,weight='bold')
    fig.text(.03,.905,'同场开发数据   ·   各次目标 60°   ·   四次实机记录均标记中止   ·   未做独立盲验',
             color=MUTED,fontsize=11)
    legend=[Line2D([0],[0],color=c,ls=ls,lw=lw) for _,c,ls,lw in SERIES]
    legend.append(Line2D([0],[0],color=CUT,ls=':',lw=1.6))
    fig.legend(legend,['实机 IMU','固定 MIT 开环','同 SE2 策略闭环','SE2 归零'],
               loc='center right',bbox_to_anchor=(.985,.944),ncol=4,frameon=False,handlelength=2.3,
               labelcolor=INK,columnspacing=1.4,fontsize=10.5)
    fig.text(.969,.905,'正值为左转，负值为右转    /    角度单位 °    /    时间单位 s',
             color=MUTED,fontsize=10,ha='right')
    fig.add_artist(Line2D([.03,.97],[.886,.886],color=GRID,lw=1.25,transform=fig.transFigure))
    # Same vertical scale across a row, except signed yaw uses one range per turn direction.
    left=.146
    width=.181
    axes=[]
    for j,(bottom,height,name,tag,sub,color) in enumerate([
            (.643,.172,'相对航向','从对齐起点计时','实机与两种仿真',INK),
            (.448,.14,'归零后回摆','从归零时刻计时','各自扣除归零角',INK),
            (.271,.121,'开环倾角差','从对齐起点计时','开环减实机',AMBER),
            (.096,.121,'闭环倾角差','从对齐起点计时','闭环减实机',TEAL)]):
        center=bottom+height/2
        fig.text(.03,center+.021,name,color=color,weight='bold',fontsize=13)
        fig.text(.03,center-.006,sub,color=MUTED,fontsize=9.6)
        fig.text(.03,center-.031,tag,color=MUTED,fontsize=9.6)
        row=[]
        for col,(t,after,zero,values) in enumerate(cases):
            x=left+col*.216
            ax=fig.add_axes([x,bottom,width,height])
            ax.set_axisbelow(True)
            ax.grid(axis='y',color=GRID,lw=.7)
            ax.tick_params(length=0,pad=4,labelsize=9.4)
            ax.axhline(0,color='#97AABC',lw=.85,zorder=1)
            if j!=1:
                ax.axvline(zero,lw=1.35,ls=':',color=CUT,zorder=2)
            if j==0:
                fig.text(x,.839,LABELS[col],weight='bold',fontsize=13,color=INK)
                fig.text(x+width,.839,f'归零  {zero:.2f} s',ha='right',color=MUTED,fontsize=10)
            for k,(_,c,ls,lw) in enumerate(SERIES):
                if j>=2 and k!=j-1:
                    continue
                y=values[k][min(j,2)]
                if j>=2:
                    ls='-'
                    lw=1.1
                    ax.fill_between(t,y,0,color=c,alpha=.1,lw=0)
                    ax.text(.98,.93,f'最大绝对差  {np.max(np.abs(y)):.2f}°',transform=ax.transAxes,
                            va='top',ha='right',color=c,fontsize=9.7,zorder=10,
                            bbox=dict(facecolor='white',edgecolor='none',pad=1.3,alpha=.86))
                ax.plot(after if j==1 else t,y,color=c,ls=ls,lw=lw,zorder=4 if k==0 else 3)
            row.append(ax)
        axes.append(row)
    for j,row in enumerate(axes):
        xmax=max(v[1 if j==1 else 0][-1] for v in cases)
        step=2 if j==1 else 5
        xmax=step*np.ceil(xmax/step)
        for col,ax in enumerate(row):
            group=row[(col//2)*2:(col//2+1)*2] if j==0 else row
            lo=min(0.,*(a.dataLim.ymin for a in group))
            hi=max(0.,*(a.dataLim.ymax for a in group))
            height=max(.5,hi-lo)
            ax.set_ylim(lo-.07*height,hi+(.32 if j>=2 else .08)*height)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if j==0 else 4,steps=[1,2,2.5,4,5,10]))
            ax.set_xlim(0,xmax)
            ax.set_xticks(np.arange(0,xmax+.1,step))
    fig.add_artist(Line2D([.03,.97],[.053,.053],color=GRID,lw=1.1,transform=fig.transFigure))
    fig.text(.03,.021,'归零为板端 SE2 首次回读零速。回摆按各自航向在归零时刻的线性插值计算。倾角差为正表示仿真比实机更倾斜。',color=MUTED,fontsize=10)
    fig.text(.97,.021,'C 场    /    SR9 ref_j    /    同一 IMU 采样时刻',ha='right',color=MUTED,fontsize=10)
    return fig


def render(path):
    files=[path/('转向对照.'+ext) for ext in ['png','svg']]
    for out in files:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
    index=path/'index.json'
    if index.exists():
        info=json.loads(index.read_bytes())
        if info['independent'] is not False or info['physical_transfer'] is not False:
            raise ValueError('development data only')
        for case in CASES:
            item=path/(case+'.npz')
            if hashlib.sha256(item.read_bytes()).hexdigest()!=info['files'][item.name]:
                raise ValueError('changed SR11 curves')
    data=[sample(path/(name+'.npz')) for name in CASES]
    with plt.rc_context(STYLE):
        fig=draw(data)
        try:
            blobs=[]
            for out in files:
                b=BytesIO()
                fig.savefig(b,format=out.suffix[1:],dpi=145,
                            metadata={'Date':None} if out.suffix=='.svg' else {})
                blobs.append(b.getvalue())
            for out,blob in zip(files,blobs):
                with out.open('xb') as f:
                    f.write(blob)
                print(out)
        finally:
            plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    render(parser.parse_args().out)
