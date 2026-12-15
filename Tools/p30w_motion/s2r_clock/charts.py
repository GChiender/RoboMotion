"""Generate the comparison figure from result tables alone."""
import sys,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def run(root,out):
    clk,err={},{}
    for d in ['开发','复验']:
        for r in rows(root/d/'时钟.csv'):
            if r['age']=='0':clk[r['source'],r['mode']]=float(r['mae'])
        for r in rows(root/d/'误差.csv'):
            if r['age']=='0' and r['horizon']=='whole':err[r['source'],r['mode']]=float(r['wheel'])
    names='CL2 CR1 D1 CL3 CR2 D2'.split()
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.unicode_minus':False})
    slate='#263e55';teal='#037567';warm='#b64d24';muted='#62798f'
    fig,axes=plt.subplots(1,3,figsize=(12.8,5.1),gridspec_kw=dict(width_ratios=[1.2,1.1,1]))
    fig.subplots_adjust(left=.068,right=.98,top=.73,bottom=.205,wspace=.37)
    fig.text(.03,.905,'P30W    |    策略发布时间已接近实测，轮速与起步响应仍有差距',fontsize=18,color=slate,weight='bold')
    fig.text(.03,.825,'本台历史转向数据    /    上三行用于开发，下三行用于复验    /    右图为同段 MIT 驱动，起步前 100 ms 初始化',color=muted)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e5eaee')
        for s in ax.spines.values():s.set_visible(False)
        ax.tick_params(length=0,colors=slate)
    for ax,d,title,limit in zip(axes[:2],[clk,err],['发令时刻平均绝对误差  (ms)','自主积分轮速 RMSE  (rad/s)'],[10,3.5]):
        ax.set_title(title,loc='left',fontsize=12,color=slate,pad=12)
        ax.set_yticks(range(6),names);ax.set_ylim(5.55,-.55);ax.set_xlim(0,limit)
        ax.axhline(2.5,color='#acbbc6',lw=1)
        for i,n in enumerate(names):
            for mode,dy,c in [('fixed',-.17,muted),('both',.17,teal)]:
                value=d[n,mode]
                ax.barh(i+dy,value,height=.28,color=c)
                ax.text(value+.024*limit,i+dy,format(value,'.3f'),va='center',color=c,fontsize=9)
    axes[1].axvline(.15,lw=1,color=warm,ls='--')
    ax=axes[2]
    ax.set_title('实测 21 条轮轴边沿能配上多少',loc='left',fontsize=12,color=slate,pad=12)
    cases=[r for r in rows(root/'响应/汇总.csv') if r['age']=='100' and r['cohort']=='both']
    assert [r['model'] for r in cases]==['sr9','fit1','delay','physical']
    for i,r in enumerate(cases):
        n=int(r['n']);p=int(r['paired']);f=int(r['feasible'])
        ax.barh(i,n,color='#e3e9ee',height=.48)
        ax.barh(i,p,color=muted,height=.48)
        ax.barh(i,f,color=teal,height=.48)
        ax.text(p+.5,i,f'{p} 条配对',va='center',fontsize=9,color=slate)
        ax.text(f/2,i,str(f),va='center',ha='center',fontsize=9,color='white')
    ax.set_yticks(range(4),['SR9','fit1','仅延时','仅物理']);ax.set_xlim(0,21);ax.set_xticks([0,5,10,15,21]);ax.invert_yaxis()
    fig.text(.034,.087,'左、中图',color=slate);fig.text(.093,.087,'■ 原时钟',color=muted);fig.text(.168,.087,'■ 校正后',color=teal)
    fig.text(.25,.087,'┆ 轮速逐轴筛查线 0.15 rad/s',color=warm)
    fig.text(.55,.087,'右图',color=slate);fig.text(.59,.087,'■ 时差区间全部落在 ±4 ms 内',color=teal)
    fig.text(.79,.087,'■ 其余已配对',color=muted);fig.text(.889,.087,'浅灰为未配对',color=slate)
    with out.open('xb') as f:fig.savefig(f,dpi=115,format='png')
    plt.close(fig)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
