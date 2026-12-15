"""Generate the planning atlas and paired comparisons from the run directory."""
import sys,csv,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from patrol30.scenes import scenes
from patrol30.extra import extra
from s2r_rgb.unseen import unseen

NAVY='#132d46'
SEA='#008572'
ORG='#ca572c'
GREY='#60758a'
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
    'text.color':NAVY,'axes.edgecolor':'#ccd6dc','axes.labelcolor':GREY,'ytick.color':GREY,'xtick.color':GREY})


def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def maps(root,all48):
    data=root/'新增巡检'
    out=root/('巡检布局48.png' if all48 else '新增巡检轨迹.png')
    rooms=json.loads((data/'design.json').read_text())['layouts']
    if all48:rooms=scenes()+extra()+unseen()+rooms
    entries=read(data/'布局48.csv')
    fig,axs=plt.subplots(8 if all48 else 2,6 if all48 else 3,figsize=(19,25) if all48 else (14,9.3))
    fig.subplots_adjust(left=.036,right=.964,top=.92 if all48 else .835,bottom=.048 if all48 else .084,
                        wspace=.18,hspace=.40 if all48 else .43)
    fig.text(.042,.97 if all48 else .931,'P30W   /   48 种巡检布局' if all48 else 'P43–48   /   新增六种环境的巡检轨迹',
             fontsize=23,fontweight='bold')
    sub='按 0.1 米栅格检查占地，剔除旋转和镜像重复。每图都有三个巡点和返程。' if all48 else '原机 URDF · SR9 · 本地 Agent · 仿真位置反馈     /     每图另跑 fit1 和接触候选，合计 18 趟。'
    fig.text(.042,.948 if all48 else .89,sub,color=GREY,fontsize=13)
    for ax,scene in zip(axs.flat,rooms):
        sid=scene['id']
        row=next(r for r in entries if r['layout']==sid)
        w,h=scene['size']
        ax.set(xlim=(0,w),ylim=(0,h),aspect='equal',xticks=[],yticks=[])
        ax.set_facecolor('#f1f5f8')
        for a,b,c,d,z in scene['boxes']:ax.add_patch(Rectangle((a,b),c-a,d-b,fc='#8598a8',lw=0))
        if not all48:
            with np.load(data/'sr9'/(sid+'.npz')) as f:a=f['plant'][:,:2]
            for t in (int(np.floor(len(a)*.26)),int(np.floor(len(a)*.52)),int(np.floor(len(a)*.77))):
                ax.annotate('',a[t+48],a[t],arrowprops=dict(arrowstyle='-|>',color=SEA,lw=1.65,mutation_scale=12))
            ax.plot(*a.T,lw=1.8,color=SEA,alpha=.9)
        for j,(x,y) in enumerate([scene['start'],*scene['points']]):
            ax.scatter(x,y,s=110 if all48 else 217,c=ORG if j==0 else NAVY,zorder=4)
            ax.text(x,y,str(j) if j else 'H',ha='center',va='center',color='white',fontsize=7.3 if all48 else 9,zorder=5)
        ax.set_title(sid+'  '+scene['name'],loc='left',fontsize=12 if all48 else 13.3,color=NAVY,pad=8)
        ax.text(0,-.096,f'{w} × {h} m     {row["tasks"]} 个步骤     计划 {float(row["length_m"]):.1f} m',
                transform=ax.transAxes,fontsize=9,color=GREY)
    fig.text(.042,.016 if all48 else .022,'H  起点与返航点       1 / 2 / 3  巡检顺序       灰色为障碍物       各图独立等比例绘制，场景为人工建模。',fontsize=11,color=GREY)
    with out.open('xb') as f:fig.savefig(f,format='png',dpi=140)
    plt.close(fig)


def errors(root):
    orig=read(root/'综合复核/起点对照.csv')
    shift=read(root/'共同时序/对照.csv')
    score=read(root/'复核索引/自主逐轴.csv')
    fig,axs=plt.subplots(1,2,figsize=(14,5.5))
    fig.subplots_adjust(left=.09,right=.94,bottom=.19,top=.70,wspace=.37)
    fig.text(.05,.885,'短窗改善，整段转向仍有偏差',fontsize=22,fontweight='bold')
    fig.text(.05,.809,'P30W-C0-HW0D3   /   同一批历史动作，两项指标都越小越好。D2 为同场后段，C 为已中止的旧慢转。',fontsize=12,color=GREY)
    for ax in axs:
        ax.spines[['top','right','bottom']].set_visible(False)
        ax.grid(axis='x',alpha=.22)
        ax.invert_yaxis()
        ax.tick_params(length=0,pad=6)
    for i,n in enumerate(['D2L','D2R','CL3','CR2']):
        a=float(next(x['speed'] for x in orig if x['speed_init']=='zero' and x['model']=='wheel' and x['source']==n))
        b=float(next(x['speed'] for x in shift if x['model']=='shared' and x['source']==n))
        for y,v,c in [(i-.158,a,GREY),(i+.158,b,SEA)]:
            axs[0].barh(y,v,height=.264,color=c)
            axs[0].text(v+.005,y,f'{v:.3f}',va='center')
    axs[0].set_yticks(range(4),['D2 左','D2 右','C 左 3','C 右 2'])
    axs[0].set_xlim(0,.39)
    axs[0].axvline(.15,ls='--',c=ORG)
    axs[0].set_title('200 ms 窗 · 四轮速度 RMSE（rad/s）',loc='left',pad=12,fontsize=14,color=NAVY)
    for i,n in enumerate(['D2','CL3','CR2']):
        for j,tag in enumerate(['sr9','contact','shared']):
            v=float(next(x['yaw_rmse_deg'] for x in score if x['phase']=='0' and x['tag']==tag and x['name']==n))
            y=i+(j-1)*.246
            axs[1].barh(y,v,height=.21,color=[NAVY,GREY,SEA][j])
            axs[1].text(v+.084,y,f'{v:.2f}',va='center')
    axs[1].set_yticks(range(3),['D2 双向','C 左 3','C 右 2'])
    axs[1].set_xlim(0,7.7)
    axs[1].set_title('整段自主积分 · 航向 RMSE（度）',loc='left',pad=12,fontsize=14,color=NAVY)
    fig.text(.06,.065,'灰  fit1 零初速   /   绿  接触、垂向初速及统一延时   /   虚线  0.15 初筛',fontsize=10,color=GREY)
    fig.text(.55,.065,'蓝  SR9   /   灰  接触候选   /   绿  接触及统一延时',fontsize=10,color=GREY)
    with (root/'结果对照.png').open('xb') as f:fig.savefig(f,format='png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    maps(folder,False)
    maps(folder,True)
    errors(folder)
