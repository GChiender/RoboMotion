"""Show causal timing limitations without exporting source pictures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from .vision_run import Path,sys,read,offline,np,verify
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
def main(root):
    verify(root)
    rows=read(root/'D2/轻量/评分.csv')
    fig,ax=plt.subplots(3,1,figsize=(10.8,7.1),sharex=True)
    times=(np.array([int(z['board']) for z in rows])-int(rows[0]['board']))/1.e9
    data=lambda k:np.array([float(r[k]) if r[k] else np.nan for r in rows])
    label0='#087674';label1='#aa5b1c';label2='#546184'
    ax[0].plot(times,data('imu_rate'),label='IMU 区间平均',color=label2)
    ax[0].plot(times,data('vision_rate'),label='轻量双摄',color=label0,lw=1.2)
    ax[1].plot(times,data('raw')-data('imu'),label='原始累加',color=label2)
    ax[1].plot(times,data('vision')-data('imu'),label='起点复核后',color=label0)
    ax[2].plot(times,data('vision')-data('imu_now'),label='沿用画面角度',color=label1)
    ax[2].plot(times,data('forecast')-data('imu_now'),label='外推至最新惯导板时',color=label0)
    for k,(a,title) in enumerate(zip(ax,['角速度（度/秒）','图像时刻角差（度）','双图收齐时角差（度）'])):
        for t in times[data('held')==1]:
            a.axvline(t,color='#476685',lw=1,ls=':')
        a.set_ylabel(title,fontproperties=font)
        a.axhline(0,color='gray',alpha=.25)
        a.legend(prop=font,loc='upper right',ncol=2,bbox_to_anchor=(1.,1.24),frameon=False)
        a.grid(alpha=.13)
        a.spines[['top','right']].set_visible(False)
        a.set_xlim(0,times[-1])
    ax[-1].set_xlabel('从 D2 首对画面起计（秒）　竖虚线为视觉首次确认低角速度',fontproperties=font)
    fig.suptitle('P30W · 历史双摄逐帧回放与 IMU 对照',fontproperties=font,fontsize=16,x=.07,ha='left')
    fig.tight_layout()
    with (root/'时间与角差.png').open('xb') as fp:fig.savefig(fp,dpi=120,format='png',metadata={'Software':None})
    plt.close(fig)
if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
