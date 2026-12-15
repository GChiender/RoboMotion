"""Generate a standalone chart from the frozen underlying measurements and scores."""
import sys,json,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt


def draw(root):
    ink='#16344B'
    grey='#94AABC'
    accent='#007E75'
    red='#BA462A'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':ink,
                        'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#D1DDE2',
                        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
    fig=plt.figure(figsize=(12.6,7.7),dpi=118)
    fig.text(.07,.937,'P30W    /    坐下姿态与卸力响应',fontsize=21,weight='bold')
    fig.text(.07,.896,'A0、B6 用于选参。C79 和 C184 属于同一场，D27 来自另一场。所有结果均为历史记录复核。')
    layout=fig.add_gridspec(2,2,hspace=.56,wspace=.25,left=.07,right=.96,top=.79,bottom=.12,height_ratios=[1,1.05])
    names=['A0','B6','C79','C184','D27']
    def stats(sub,n,tag,part):
        return json.loads((root/sub/(n+'_'+tag+'.json')).read_text())['scores'][part]
    for i,(label,sub,tags,part,lim,fmt) in enumerate([
        ('坐下   /   重力方向 RMSE（°）','起点姿态',['nominal','local'],'sit',1.,'.2f'),
        ('卸力后 300 ms   /   陀螺最差轴 RMSE（rad/s）','卸力接触',['baseline','fit'],'release',.05,'.3f')]):
        ax=fig.add_subplot(layout[0,i])
        ax.set_title(label,loc='left',fontweight='bold',pad=22)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E8EEF1')
        ax.axhline(lim,color=red,ls='--',lw=1)
        x=np.arange(len(names))
        for j,tag in enumerate(tags):
            rows=[stats(sub,n,tag,part) for n in names]
            y=[r['gravity_rmse_deg'] if not i else max(r['gyro_rad_s']) for r in rows]
            bars=ax.bar(x+.35*(j-.5),y,.32,color=[grey,accent][j])
            ax.bar_label(bars,labels=[format(m,fmt) for m in y],fontsize=8,padding=3)
        ax.set_xticks(x,names)
        ax.set_ylim(0,[1.75,.091][i])
        ax.text(0,1.015,['灰色为默认姿态，绿色为使用本段静止起点','灰色为原接触参数，绿色为只调整大腿接触'][i],
                transform=ax.transAxes,fontsize=9)
    ax=fig.add_subplot(layout[1,:])
    ax.set_title('前小腿卸力   /   实测减仿真的响应时差（ms）',loc='left',fontweight='bold',pad=18)
    ax.axhspan(-4,4,color='#E1F2EB')
    ax.axhline(0,color=ink,lw=.7)
    ax.axhline(4,color=red,lw=.9,ls='--')
    ax.axhline(-4,color=red,lw=.9,ls='--')
    with (root/'等效滞后/边沿时延.csv').open(encoding='utf-8-sig') as f:
        data={(r['segment'],r['joint'],r['model']):r for r in csv.DictReader(f) if r['phase']=='release'}
    labels=[]
    for k,(name,side) in enumerate((n,l) for n in names[2:] for l in ('FL','FR')):
        labels.append(name+('  左前' if side=='FL' else '  右前'))
        for j,m in enumerate(('lag0','lag6')):
            r=data[name,side+'_calf_joint',m]
            lo,hi=json.loads(r['bracket_ms'])
            d=float(r['real_minus_sim_ms'])
            c=grey if not j else (accent if r['interval_within_4ms']=='True' else red)
            ax.errorbar(k+.17*(j-.5),d,[[d-lo],[hi-d]],marker='o',ms=6,capsize=5,lw=2,color=c)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_yticks([-4,0,4,8,12])
    ax.set_xlim(-.5,5.5)
    ax.set_ylim(-5.1,15)
    fig.text(.07,.04,'灰色为 0 ms，彩色为 6 ms 等效滞后，摩擦约束阻抗均为 0.89。误差棒为采样区间，红色表示部分越过 ±4 ms。')
    with (root/'起坐跨场误差.png').open('xb') as f:fig.savefig(f,format='png')
    plt.close(fig)


if __name__=='__main__':draw(Path(sys.argv[1]))
