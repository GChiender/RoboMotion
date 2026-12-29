"""Evidence plots from immutable local CSV/NPZ records. Uses a non-interactive backend."""
from pathlib import Path
import json,csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

BASE=Path(__file__).resolve().parent
E=BASE/'verified'
RUNS=E/'decision_runs'
out=BASE
INK='#182E44';GREY='#52697D';LINE='#DCE4EA';AMBER='#AF500D';TEAL='#00796D';BLUE='#2C60AD';INK2='#304C69'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
'font.size':11,'legend.frameon':False,'text.color':INK,'axes.edgecolor':LINE,'axes.labelcolor':GREY,'axes.titleweight':'bold',
'axes.titlecolor':INK,'xtick.color':GREY,'ytick.color':GREY,'axes.unicode_minus':False,'axes.axisbelow':True})
def load(path):
    with np.load(path,allow_pickle=False)as f:return dict(f)
def table(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def canvas(title,subtitle,rows,cols,height=8):
    fig,axes=plt.subplots(rows,cols,figsize=(14,height))
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.075,right=.975,top=1.-1.62/height,bottom=.91/height,wspace=.23,hspace=.57)
    for ax in np.ravel(axes):
        ax.grid(axis='y',color=LINE,lw=.75)
        ax.tick_params(length=0,pad=7)
    fig.text(.04,1.-.52/height,title,fontsize=21,weight='bold',ha='left')
    fig.text(.04,1.-.94/height,subtitle,color=GREY,fontsize=12)
    return fig,np.ravel(axes)
def save(fig,filename,note):
    fig.text(.04,.14/fig.get_size_inches()[1],note,color=GREY,fontsize=10)
    fig.savefig(out/filename,dpi=152,facecolor='white',metadata={'Software':'RoboMotion offline simulation'})
    plt.close(fig)
def spin():
    fig,(a,b,c,d)=canvas('P30W    换向时，固定时长与目标角决定了不同的结果',
          'μ = 0.9    /    首段右转、停 20 ms、再左转    /    第二段目标 +74.48°    /    角度从再次起步计',2,2,8.6)
    for version,label,color in [('joined','旧版 1 秒',AMBER),('timed','限速 1 秒',BLUE),('both','两段追角',TEAL)]:
        h=load(RUNS/(version+'_0.9_-1.3_150_50.npz'))
        j=int(h['start'])
        y=np.degrees(np.unwrap(h['yaw']))
        t=(np.arange(len(y))-j)*.02
        a.plot(t,y-y[j],color=color,lw=2.5,label=label)
        om=h['body'][:,5]
        b.plot((np.arange(len(om))+1-j*40)*.0005,om,lw=1.4,color=color)
    a.axhline(np.degrees(1.30),ls='--',color=GREY,lw=1.1)
    a.axvline(1.,color=GREY,ls=':',lw=1.0)
    a.set(xlim=(0,3.4),ylim=(-10,85),xlabel='重启后时间  /  s',ylabel='相对转角  /  °')
    a.set_title('A    到第 1 秒，追角模式也只转了 33.27°',loc='left',pad=11)
    a.legend(ncol=3,loc='lower right',fontsize=10)
    for v in [1.3,-1.3]:b.axhline(v,color=GREY,ls='--',lw=1.)
    b.set(xlim=(-.22,2.95),ylim=(-1.9,2.),xlabel='重启后时间  /  s',ylabel='机身偏航速度  /  rad/s')
    b.set_title('B    旧版峰值 1.75，追角模式全程低于 1.30',loc='left',pad=11)
    for label,col,p in [('上一版',AMBER,BASE/'reference/rebound.npz'),('新反馈',TEAL,E/'feedback/rebound.npz')]:
        h=load(p);off=int(h['off']);j=int(h['start'])
        y=np.degrees(np.unwrap(h['yaw']))
        t=(np.arange(len(y))-off)*.02
        c.plot(t,y-y[j]+np.degrees(1.3*175*.02),color=col,label=label,lw=2.5)
    c.axhline(2,color=GREY,ls='--',lw=1.);c.axvline(0,color=GREY,ls=':',lw=1.)
    c.set(xlim=(-.25,1.5),ylim=(-3.,4.),xlabel='相对归零时间  /  s',ylabel='角度误差  /  °')
    c.set_title('C    另一个长转反例，归零后回摆减小',loc='left',pad=11)
    c.legend(loc='lower right',ncol=2)
    data=[('开发扫描',BASE/'balanced/sweep.csv'),('旧组合',BASE/'balanced/independent.csv'),('新组合',E/'blind/new.csv')]
    for i,(name,f) in enumerate(data):
        err=np.sort([abs(float(v['error']))for v in table(f)])
        d.plot(err,100*np.arange(1,len(err)+1)/len(err),color=(GREY,BLUE,TEAL)[i],lw=2.2,label=f'{name}  {len(err)}')
    d.set(xlim=(0,2.1),ylim=(0,105),ylabel='累计占比  /  %',xlabel='归零 4 秒后绝对误差  /  °')
    d.axvline(2,color=GREY,ls='--',lw=1.)
    d.set_title('D    新组合 720 条，最大误差 1.64°',loc='left',pad=11)
    d.legend(loc='lower right',fontsize=10)
    save(fig,'转角与回摆.png','仅为 MuJoCo 仿真。A、B 为同一短动作。C 为方向相反、目标 175 拍的长转。D 取末 500 ms 的中位角度，三组分开统计。')
def loads():
    fig,(a,b,c,d)=canvas('P30W    同速重启的左后轮与四轮载荷',
      'μ = 0.9    /    同向右转、停 40 ms、再右转    /    两条曲线的请求、受理速度、增益与限矩完全相同',2,2,8.6)
    for i,(name,col,p)in enumerate([('原控制',AMBER,BASE/'reference/direct.npz'),('支撑调整',TEAL,E/'centered/step_0.9_-1.3_150_2.npz')]):
        h=load(p);j=int(h['start'])*40
        f=h['normal'];rl=f[:,2]
        avg=lambda w:np.convolve(w,np.ones(40)/40,'valid')
        a.plot((np.arange(len(rl))-j)*.0005,rl,color=col,lw=1.1,label=name)
        b.plot(np.arange(960)*.5,rl[j:j+960],color=col,lw=1.7)
        c.plot(np.arange(40,961)*.5,avg(rl[j:j+960]),color=col,lw=2.)
        peaks=[avg(q).max()for q in f[j:j+960].T]
        bars=d.bar(np.arange(4)+.35*(i-.5),peaks,width=.335,color=col,label=name)
        d.bar_label(bars,fmt='%.0f',padding=3,fontsize=10)
    a.axvline(0,ls='--',color=GREY,lw=1.)
    a.set(xlim=(-3.1,4.5),ylim=(0,1700),ylabel='法向力  /  N',xlabel='相对重启时间  /  s')
    a.legend(ncol=2,fontsize=10)
    a.set_title('A    左后轮全周期峰值从 1,589 降至 1,037 N',loc='left',pad=10)
    b.set(xlim=(0,480),ylim=(0,960),xlabel='重启后时间  /  ms',ylabel='左后轮法向力  /  N')
    b.set_title('B    前 480 ms 峰值从 838 降至 828 N',loc='left',pad=10)
    c.set(xlim=(0,480),ylim=(0,360),xlabel='20 ms 窗口结束时间  /  ms',ylabel='左后轮平均力  /  N')
    c.set_title('C    前 480 ms 左后轮均值峰值从 308 降至 289 N',loc='left',pad=10)
    d.set(ylim=(0,530),xticks=range(4),xticklabels=['左前','右前','左后','右后'],ylabel='20 ms 均值峰值  /  N')
    d.set_title('D    前 480 ms 右前轮均值峰值反而增大',loc='left',pad=10)
    save(fig,'左后轮接地.png','仅为同速压力对照。两次均超过 1.3 rad/s 开发限值。接触力按 0.5 ms 物理步取值，20 ms 窗由连续 40 步构成。')
def braking():
    data=table(E/'segments/contrasts.csv')
    review=json.loads((E/'results/decision.json').read_text())
    fig,(a,b,c,d)=canvas('中速制动    |    执行延迟改变后，可重复的改善方向明显减少',
      'P30W   /   200 条开发指令 × 3 档摩擦。固定 1σ 方向、符号和时窗，只计在全部指定条件下都成立的动作。',2,2,8.8)
    for mu,color in [('0.5',BLUE),('0.7',TEAL),('0.9',AMBER)]:
        t=[r for r in data if r['mu']==mu]
        a.scatter([int(r['case']) for r in t],[float(r['full'])for r in t],s=12,alpha=.78,label='μ = '+mu,color=color,edgecolors='none')
    a.axhline(0,color=INK,lw=.75)
    for y in [-1.,1.]:a.axhline(y,color=GREY,lw=.7,ls='--')
    a.set(xlim=(-4,204),ylim=(-4.5,5.),xlabel='开发动作编号',ylabel='停车角变化  /  °')
    a.set_title('A    全轴延后 4 ms，10 条变化超过 1°',loc='left',pad=10)
    a.legend(loc='lower left',fontsize=9,ncol=3)
    v=sorted((r for r in data if abs(float(r['full']))>1),key=lambda r:int(r['case']))
    assert len(v)==10
    x=np.arange(len(v))
    for j,(n,label,color) in enumerate([('history','历史段',BLUE),('braking','减速段',TEAL),('coast','零输入段',AMBER)]):
        b.bar(x+(j-1)*.25,[float(r['part_'+n])for r in v],.24,color=color,label=label)
    b.axhline(0,color=INK,lw=.75)
    b.set(xticks=x,xticklabels=[r['case']for r in v],ylim=(-3.7,5.2),xlabel='变化超过 1° 的动作编号',ylabel='分段贡献  /  °')
    b.legend(loc='upper right',ncol=3,fontsize=9)
    b.set_title('B    其中 7 条受减速前历史影响最大',loc='left',pad=10)
    angle=review['directions']['per_scope']
    joint=review['objective']['common_sign']
    more=review['intersection']['results']
    x=np.arange(3)
    for j,(label,color,vec) in enumerate([('角差减小',BLUE,[angle[k]['profiles']for k in ('nominal','one_ms','all')]),
      ('同时提高回报',TEAL,[t['joint']['profiles']for t in (joint,more['one_ms'],more['all'])]),
      ('再约束峰值',AMBER,[t['strict']['profiles']for t in (joint,more['one_ms'],more['all'])])]):
        z=c.bar(x+.245*(j-1),vec,.225,color=color,label=label)
        c.bar_label(z,padding=3,fontsize=10)
    c.set(xticks=x,xticklabels=['名义延迟','再加 1 ms 各组','再加 4 ms 压力组'],ylim=(0,210),ylabel='存在改善方向的动作数  /  200')
    c.legend(loc='upper right',fontsize=9)
    c.set_title('C    覆盖全部 8 档延迟后，9 条满足三项要求',loc='left',pad=10)
    m=review['objective']['results']['all']
    u=m['largest_undiscounted_penalty']
    labels=['侧向速度','偏航角速度','纵向速度','残差变化','归零']
    y=np.arange(5)
    z=d.barh(y,[u[k]for k in ('lateral','yaw','longitudinal','variation','reset')],color=[AMBER]+[INK2]*4,height=.56)
    d.set(yticks=y,yticklabels=labels,xlim=(0,3000),xlabel='未折扣代价中增量最大项的次数')
    d.invert_yaxis()
    d.bar_label(z,padding=4)
    d.grid(False);d.grid(axis='x',color=LINE,lw=.75)
    d.set_title('D    3,262 次角差变小，折扣回报未提高',loc='left',pad=10)
    save(fig,'制动敏感性.png','A、B 比较同一输入的两次停车角。C 逐条约束零输入段峰值角差、平面位移与机身倾角。D 在名义执行延迟下按有符号扰动计数。均为仿真诊断。')

if __name__=='__main__':
    import argparse
    plots={'spin':spin,'loads':loads,'braking':braking}
    parser=argparse.ArgumentParser()
    parser.add_argument('figures',nargs='+',choices=plots)
    for name in parser.parse_args().figures:plots[name]()
