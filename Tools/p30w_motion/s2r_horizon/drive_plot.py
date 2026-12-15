"""Two distinct command conditions on the exact same initial windows."""
import sys
from pathlib import Path
from s2r_mission.initial_plot import Image, ImageDraw, ImageFont, rows


def plot(src,out):
    data=rows(src/'分组误差.csv')
    canvas=Image.new('RGB',(2260,1080),'white')
    draw=ImageDraw.Draw(canvas)
    dark='#112E44'
    def label(x,y,text,size=18,color=dark,anchor='lm'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',2*size,index=2)
        draw.text((x*2,y*2),text,font=font,fill=color,anchor=anchor)
    label(40,43,'同一组 79 个 D2 转向窗口，200 ms 末的预测误差',29)
    label(40,90,'越低越好　　轮轴误差降低，航向误差增加。回放组使用截点后的真实 MIT，不计作自主预测。',18)
    for j,key in enumerate(('wheel_rad_s','heading_deg')):
        x=185+j*450
        label(x,151,['四轮合计 RMSE　rad/s','航向 RMSE　°'][j],21)
        for i,(kind,name) in enumerate((('autonomous','自主预测'),('recorded','实测指令回放'))):
            y=192+145*i
            if j==0:label(42,y+42,name,18)
            for h,model in enumerate(('full','common_history')):
                a,=[r for r in data if r['input']==kind and r['model']==model and r['ms']=='200'and r['source']=='D2']
                value=float(a[key])
                pos=y+h*47
                color=['#365675','#B14922'][h]
                draw.rectangle((x*2,pos*2,(x+value*295)*2,(pos+33)*2),fill=color)
                label(x+value*295+9,pos+16,f'{value:.4f}',17,color)
    label(40,485,'蓝色　原方案 full',18,'#365675')
    label(265,485,'橙色　五拍初态与全轴 5 ms',18,'#B14922')
    label(1090,485,'P30W-C0-HW0D3　/　历史记录复核',16,dark,'rm')
    with (out/'轮速与航向.png').open('xb')as f:canvas.resize((1130,540),Image.Resampling.LANCZOS).save(f,'PNG')
if __name__=='__main__':plot(*map(Path,sys.argv[1:]))
