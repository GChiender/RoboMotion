"""Only numeric evidence is plotted, without camera imagery."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from .optic_extract import offline,read,require
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
def main(out):
    data=read(out/'D2/同点.csv')
    parts=read(out/'轮腿/逐侧.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,event,s in zip(axes,['3','4'],[1,-1]):
        group=[r for r in data if r['event']==event and r['phase'].startswith('after')]
        require(len(group)==10 and all(r['valid']=='1' for r in group),'evidence')
        times=[];kin=[]
        for r in group:
            a,b=[q for q in parts if q['event']==event and q['phase']==r['phase'] and q['source']=='real']
            times.append(sum(int(x['t1'])-int(x['t0']) for x in [a,b])/2.e6)
            kin.append((float(a['yaw'])+float(b['yaw']))*.5*s)
        for key,label,c,m in [('visual','双摄直接配准','#117a75','o'),('imu','实机 IMU','#884ab0','x'),
            ('kin','关节反算','#0069a7','+'),('sr9','SR9 仿真','#bd4b1b','s'),('selected','另一组仿真','#777777','.')]:
            y=kin if key=='kin' else [float(q[key])*s for q in group]
            ax.plot([0]+times,[0]+y,label=label,marker=m,linewidth=1.6,markersize=5,markerfacecolor='white',color=c)
        ax.set_title(('左转 4917–4927 帧' if s==1 else '右转 5031–5041 帧'),fontproperties=font,fontsize=13)
        ax.set_ylim(-.07,2.83)
        ax.set_xlabel('距尾窗起点时间（ms）',fontproperties=font)
        ax.grid(alpha=.16)
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('沿原方向继续转动（度）',fontproperties=font)
    fig.suptitle('本台 P30W • D2 停车余转',fontproperties=font,fontsize=17,y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,prop=font,frameon=False)
    fig.tight_layout(rect=[0,.09,1,.99])
    with (out/'余转.png').open('xb') as fp:
        fig.savefig(fp,format='png',dpi=125,metadata={'Software':None})
    plt.close(fig)

if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
