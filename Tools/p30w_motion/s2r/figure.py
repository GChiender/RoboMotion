"""Plot actual and simulated measurements on the same board time axis."""
from pathlib import Path
import sys,csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MultipleLocator

def draw(root,path,save):
    font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    navy='#152F49';teal='#007F80';rust='#C44E22';gray='#647383'
    mpl.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#CAD4DD','axes.titlepad':10,'text.color':navy,'axes.labelcolor':gray,
        'xtick.color':gray,'ytick.color':gray,'xtick.major.size':3,'ytick.major.size':0})
    fig=plt.figure(figsize=(12.1,9.4),dpi=130)
    fig.text(.075,.947,'P30W  |  仿真航向接近实机，右后轮速度仍偏离',size=20,weight='bold')
    fig.text(.075,.907,'P30W-C0-HW0D3      /      2026-12-12      /      同场第二组，左转接右转      /      板端时钟，20 ms 间隔',size=11,color=gray)
    g=fig.add_gridspec(3,1,left=.078,right=.966,top=.835,bottom=.107,hspace=.65,height_ratios=[1,1,1.1])
    axes=[fig.add_subplot(s) for s in g]
    for ax in axes:
        ax.grid(axis='y',color='#E3EAF0',lw=.9);ax.set_axisbelow(True);ax.tick_params(axis='y',pad=8)
        ax.spines['bottom'].set_linewidth(.7)
    a,b,c=axes
    raw=np.load(path)
    folder=root/'原厂策略闭环'
    v=np.load(folder/'second_1.300_0.20.npz')
    direct=np.load(folder/'second_1.300_0.00.npz')
    reduced=np.load(root/'转向模型/second_v2.npz')
    tt=v['board']
    np.testing.assert_array_equal(tt,reduced['board'])
    t=(tt-tt[0])*1.e-9
    real=np.degrees(v['real_angle']);sim=np.degrees(v['relative_angle'])
    a.set_title('01    连续航向  (°)',loc='left',weight='bold')
    a.plot(t,real,color=navy,lw=3,label='实机 IMU')
    a.plot(t,sim,color='#17AFA5',ls='--',lw=1.7,label='原厂策略闭环 · 指令平滑')
    a.set_ylim(-80,820);a.yaxis.set_major_locator(MultipleLocator(180))
    b.set_title('02    仿真相对实机的航向误差  (°)',loc='left',weight='bold')
    for x,color,tag in [(np.degrees(direct['relative_angle']),gray,'指令直入'),(sim,teal,'指令平滑'),(np.degrees(reduced['simulated']),rust,'仅偏航降阶模型')]:
        b.plot(t,x-real,lw=1.65,color=color,label=tag)
    b.yaxis.set_major_locator(MultipleLocator(8))
    b.axhline(0,color=navy,linewidth=.6,alpha=.55)
    for ax in [a,b]:
        ax.set_xlim(0,t[-1]);ax.set_xticks(np.arange(0,23,2));ax.set_xlabel('时间 (s)',loc='right',labelpad=1)
    c.set_title('03    左转时右后轮速度  (rad/s)',loc='left',weight='bold')
    z=raw['state'][raw['state_board_ns'].searchsorted(tt,side='right')-1,list(raw['joint_names']).index('RR_foot_joint'),1]
    u=v['sim'][:,26+list(v['axis_names']).index('RR_foot_joint')]
    c.plot(t,z,lw=1.65,color=navy,label='实机反馈')
    c.plot(t,u,lw=1.65,color=teal,label='指令平滑')
    c.set_xlim(1.5,9);c.set_ylim(-2,12);c.set_xticks(np.arange(2,10));c.yaxis.set_major_locator(MultipleLocator(3))
    c.set_xlabel('时间 (s)',loc='right',labelpad=2)
    for ax in axes:
        ax.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1,1.02),fontsize=10,handlelength=2.5,columnspacing=1.6,borderaxespad=0)
    fig.text(.078,.032,'原厂策略闭环整段偏航 RMSE 从 11.83° 降至 3.34°，右后轮速度 RMSE 仍为 2.89 rad/s。仅偏航模型不预测轮速。',size=10.5,color=gray)
    fig.savefig(save/'实机仿真对照.png',facecolor='white')
    plt.close(fig)

if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
