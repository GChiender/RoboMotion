"""Summarize preserved simulation and telemetry. Does not change existing records."""
from pathlib import Path
import numpy as np
import json,sys,csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
matplotlib.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,
        'font.size':11,'text.color':'#152a40','xtick.color':'#45576b','ytick.color':'#45576b',
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#b9c7d3','axes.labelcolor':'#45576b'})
navy,blue,teal,orange='#102a43','#1b62b0','#098379','#bc4e23'


def read(p):return json.loads(p.read_text())


def draw(root,raw):
    first=root/'闭环辨识'
    next_=root/'整形与步频'
    models=read(first/'check.json')['second']+read(next_/'check.json')['second']
    axes=models[0]['joint_order']
    with (root/'全身逐轴.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['轴','单位','原闭环','只加采样时差','99组首选','重建更新时序','162组首选','筛查上限'])
        for i,n in enumerate(axes):
            wheel=n.endswith('_foot_joint')
            assert all(m['joint_order']==axes for m in models)
            w.writerow([n,'rad/s' if wheel else 'rad',*[m['per_axis_rmse_rad_or_rad_s'][i] for m in models],
                        .15 if wheel else .02])
    records=read(root/'失联停车/results.json')
    f=plt.figure(figsize=(13,10.2),facecolor='white')
    f.subplots_adjust(top=.868,bottom=.087,left=.071,right=.97,hspace=.65,wspace=.2)
    grid=f.add_gridspec(3,2,height_ratios=[1,.9,1.1])
    f.text(.066,.942,'P30W    /    巡检失联与整机转向对照',fontsize=23,weight='bold',color=navy)
    f.text(.066,.903,'C0-HW0D3     ·     36 种布局，两类失联     /     同一实录中的第二组转向     /     仅离线仿真',color='#4e637a',fontsize=12)
    ax=f.add_subplot(grid[0,:])
    ax.set_title('01   失联后的最大平面位移（cm）',loc='left',weight='bold',pad=12)
    for kind,text,col in [('silent','未收到心跳',orange),('down','明确断连',teal)]:
        data=[r['peak_from_loss_m']*100 for r in records if r['case']==kind]
        ax.plot(range(1,37),data,'o-',ms=4,color=col,lw=1.3,label=text+'   最大 %.2f cm'%max(data))
    ax.set_xticks([1,5,10,15,20,25,30,36],['P%02d'%i for i in [1,5,10,15,20,25,30,36]])
    ax.set_xlim(.6,36.4)
    ax.set_ylim(0,8.6)
    ax.set_yticks([0,2,4,6])
    ax.legend(loc='upper right',ncol=2,frameon=False,borderaxespad=.03)
    q=np.load(raw)
    a=np.load(first/'second_0_0_0_0.59_1.0.npz')
    b=np.load(next_/'second_0_0.59_1.0_0.0_0.0.npz')
    t=a['board']
    np.testing.assert_array_equal(t,b['board'])
    sec=(t-q['turn_command_board_ns'][2,0])/1e9
    mid=f.add_subplot(grid[1,:])
    mid.set_title('02   仿真相对实机的偏航角误差（°）',loc='left',weight='bold',pad=10)
    mid.axhline(0,color='#8c9aaa',lw=1)
    for z,lab,col in [(a,'原平滑',blue),(b,'重建更新时序',orange)]:
        err=np.degrees(z['relative_angle']-z['real_angle'])
        mid.plot(sec,err,label=lab+'   RMSE %.2f°'%np.mean(err**2)**.5,color=col,lw=1.6)
    mid.set_xlim(-.2,sec[-1]);mid.set_ylim(-7.4,8.4)
    mid.set_xticks([0,4,8,12,16,20,23],['0 s','4','8','12','16','20','23 s'])
    mid.legend(loc='upper right',ncol=2,frameon=False,borderaxespad=.03)
    name='RR_foot_joint'
    ix=list(q['joint_names']).index(name)
    real=q['state'][np.searchsorted(q['state_board_ns'],t,side='right')-1,ix,1]
    for i,start in enumerate((1.5,7.5)):
        bx=f.add_subplot(grid[2,i])
        bx.set_title(('03   左转前段' if i==0 else '04   左转后段')+'，右后轮速度（rad/s）',loc='left',weight='bold',pad=10)
        bx.plot(sec,real,color=navy,lw=2,label='实测')
        for z,lab,col in [(a,'原平滑',blue),(b,'重建时序',orange)]:
            bx.plot(sec,z['sim'][:,26+list(z['axis_names']).index(name)],color=col,lw=1.5,label=lab)
        bx.set_xlim(start,start+1.5);bx.set_ylim(-.8,14.8)
        bx.set_xticks(start+np.arange(4)*.5,['%.1f s'%x for x in start+np.arange(4)*.5])
        if not i:bx.legend(loc='upper center',frameon=False,ncol=3,borderaxespad=.1)
    for a in f.axes:
        a.grid(axis='y',color='#e4ebf1');a.set_axisbelow(True);a.tick_params(length=0,pad=7)
    f.text(.065,.022,'位移从首次缺报或断连时刻算起。转向时间从左转指令起算。相位随时间变化，不能折成一个固定通信时延。',color='#52677d')
    with (root/'巡检与转向.png').open('xb') as file:f.savefig(file,dpi=135,format='png')
    plt.close(f)


if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
