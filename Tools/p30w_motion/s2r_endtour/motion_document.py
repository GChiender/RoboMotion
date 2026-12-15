"""Render the pre-specified tables without collapsing historical cohorts."""
from .motion_grade import HERE,read,check,LEADS,GROUPS

def document(dest):
    get=lambda name:read(dest/(name+'.csv'))
    summary={(r['group'],int(r['lead']),r['phase'],r['arm']):r for r in get('汇总')}
    detail={(int(r['lead']),r['phase'],r['arm']):r for r in get('D9')}
    support={(r['phase'],r['arm']):r for r in get('支撑汇总') if r['group']=='All' and r['lead']=='0'}
    label={'base':'零初速','dynamic':'动力速度','static':'静力速度','equal':'四轮等权','lowest':'最低点',
          'reverse':'动力反向','effort':'原始回读','persist':'延续前窗','carry':'延续间隙和速度',
          'gap':'仅延续间隙','speed':'仅延续速度','coupled':'间隙与动力速度','depth2':'下移 2 mm','depth5':'下移 5 mm'}
    def vals(r,*ks):return [float(r[k]) for k in ks]
    physical=['|初态|余转 MAE °|平均支撑 N|支撑 MAE N|过去反馈口径 N|Δv MAE m/s|Δv 同号|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for (phase,arm),r in support.items():
        if phase=='M8' and arm=='base':continue
        angle=f"{float(r['angle_mae']):.4f}" if r['angle_mae'] else '无回放'
        physical.append('|'+label[arm]+'|'+angle+'|'+'|'.join(f'{v:.4f}' for v in
               vals(r,'force','force_mae','last_mae','dv_mae'))+'|'+r['dv_sign']+'/52|')
    groups=['|组|提前 ms|基准 °|动力速度 °|同时延续 °|仅间隙 °|仅间隙最差 °|最差轴均值增幅|仅间隙筛查|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for g in GROUPS:
        for l in sorted(LEADS):
            arms=[('M5','base'),('M5','dynamic'),('M8','carry'),('M8','gap')]
            t=[summary[g,l,p,a] for p,a in arms]
            end=t[-1]
            groups.append('|'+('C 非中止' if g=='C_nonaborted' else g)+'|'+str(l)+'|'+
                '|'.join(f"{float(r['abs_deg']):.4f}" for r in t)+
                f"|{end['worst_key']} {float(end['max_deg']):.4f}|{end['worst_axis']} {100*(float(end['ratio'])-1):+.2f}%|"+
                ('过' if end['screen']=='1' else '未过')+'|')
    d9=['|提前 ms|实测余转 °|基准误差 °|动力速度 °|同时延续 °|仅间隙 °|间隙 mm|实录 Δv m/s|间隙臂 Δv m/s|',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for l in sorted(LEADS):
        r=detail[l,'M8','gap']
        values=[float(r['observed']),*(float(detail[l,p,a]['err']) for p,a in arms),
                   float(r['gap'])*1.e3,float(r['raw_dv']),float(r['dv'])]
        d9.append('|'+str(l)+'|'+'|'.join(f'{v:+.5f}' for v in values)+'|')
    text=(HERE/'解读.md').read_text()
    for k,table in [('physics',physical),('groups',groups),('detail',d9)]:
        check(text.count('@@'+k+'@@')==1,'template')
        text=text.replace('@@'+k+'@@','\n'.join(table))
    with (dest/'报告.md').open('x') as f:f.write(text)
