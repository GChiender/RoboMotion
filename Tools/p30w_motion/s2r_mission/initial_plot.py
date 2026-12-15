"""Numerical comparisons from the recheck, with separate physical interventions."""
import sys
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def plot(folder):
    canvas = Image.new('RGB',(2920,1460),'white')
    d = ImageDraw.Draw(canvas)
    dark, muted = '#132E41','#516C79'
    blue, rust = '#007971','#AE4020'

    def label(x,y,text,size=20,ink=dark,bold=False,anchor='lm'):
        family = 'Bold' if bold else 'Regular'
        f = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+family+'.ttc',size*2,index=2)
        d.text((2*x,2*y),text,font=f,fill=ink,anchor=anchor)

    def line(x,y,a,b,color='#DEE7E9',width=1):
        d.line([2*x,2*y,2*a,2*b],fill=color,width=2*width)

    label(50,44,'P30W   /   历史复核     ·     161 个独立初始化的 200 ms 转向窗',20,muted,True)
    label(50,99,'快速转向的中段误差下降，低速右转末段略有上升',36,dark,True)
    line(50,145,1410,145)
    label(50,190,'五拍初态相对 full 的轮速 RMSE 变化',24,dark,True)
    label(50,225,'向左表示改善，单位为百分比',18,muted)
    values = {(row['source'],row['ms'],row['model']):float(row['wheel_rad_s'])
              for row in rows(folder/'复验/指标.csv')}
    for tick in (-5,-4,-3,-2,-1,0,1):
        x = 530+tick*55
        label(x,269,str(tick),16,muted,anchor='mm')
        line(x,288,x,635,muted if not tick else '#E1E8EB')
    for i,source in enumerate(('D2','CL3','CR2')):
        for j,h in enumerate(('20','100','200')):
            y = 303+39*j+125*i
            if j==1:
                label(52,y,source,21,dark,True)
            label(198,y,h+' ms',17,muted,anchor='rm')
            a = values[source,h,'history']/values[source,h,'full']*100-100
            ink = blue if a<0 else rust
            line(530,y,530+55*a,y,ink,14)
            label(700,y,f'{a:+.2f}%',18,ink,True,'rm')
    line(735,183,735,639)
    label(773,190,'CR2 第 24 窗，交换模拟指令',24,dark,True)
    label(773,225,'200 ms 时左后轮速度误差，单位 rad/s',18,muted)
    label(773,284,'初态  /  指令',18,muted)
    modes = [('full','full'),('agree','旧方案'),('history','五拍')]
    data = {(s['initial'],s['mit']):float(s['RL']) for s in rows(folder/'CR2驱动互换.csv')
            if s['time_ms']=='200'}
    for i,(a,text) in enumerate(modes):
        y = 360+i*101
        label(773,y,text,21,dark,True)
        label(956+168*i,284,text,20,dark,True,'mm')
        for j,(b,_) in enumerate(modes):
            x = 956+168*j
            v = data[a,b]
            t = min(max((v-.7)/1.6,0.),1.)
            color = tuple(round((1-t)*c+t*e)for c,e in zip((241,246,247),(174,64,32)))
            d.rectangle((2*x-157,2*y-90,2*x+157,2*y+90),fill=color)
            label(x,y,f'{v:+.3f}',25,'white' if t>.55 else dark,True,'mm')
    label(772,641,'行取初态，列取另一条仿真分支的整段 MIT。',18,muted)
    line(50,668,1410,668)
    label(50,698,'位置与接触参数固定。旧方案指滚动初速的一致性估计。以上结果仅供历史回归与下一轮实测设计。',17,muted)
    with (folder/'初速对照.png').open('xb') as f:
        canvas.resize((1460,730),Image.Resampling.LANCZOS).save(f,format='PNG')


if __name__=='__main__':
    plot(Path(sys.argv[1]))
