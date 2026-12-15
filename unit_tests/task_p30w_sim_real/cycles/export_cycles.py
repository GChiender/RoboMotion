"""Export stage-level metrics and edge evidence from the completed offline run."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
def load(name):
    return json.loads((root/name).read_bytes())
def digest(name):
    return hashlib.sha256((root/name).read_bytes()).hexdigest()
def table(name,header,rows):
    with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

data=load("cycles.json")
diag=load('diagnostics.json')
if digest('cycles.json')!=diag['source_sha256']:
    raise ValueError("changed source")
models=dict(factory="原厂基线",support="腹底支撑假设")
phases=dict(rise="起身",hold="站姿指令保持",sit="坐下",damping="卸力后 300 ms")
status=dict(estimated='越阈',preexisting_motion='已有运动',ambiguous_command='连续指令无法分离',
            no_eligible_edge_at_boundary='无合格独立驱动边沿',truncated='窗内未确认',opposite_motion='先反向',
            phase_boundary='确认跨段',no_effective_change='无有效力矩变化')
jrows,erows,srows=[],[],[]
for group,r in data['results'].items():
    for name,m in r['models'].items():
        g=diag['results'][group]['geometry'][name]
        if digest(m['curve'])!=m['sha256'] or digest(g['curve'])!=g['sha256']:
            raise ValueError("changed trace")
        with np.load(root/m['curve']) as f:
            v=dict(f)
        for phase,d in m['phases'].items():
            keys=[group,models[name],phases[phase]]
            start,end=d['start_ns'],d['stop_ns']
            srows.append(keys+[start/1e9,(end-start)/1e9,d['n_imu'],d['n_state'],d['tilt_rmse_deg'],
                             d['tilt_peak_error_deg'],(d['tilt_peak_error_ns']-start)/1e9,
                             d['gravity_rmse_deg'],d['pitch_rmse_deg'],d['roll_rmse_deg'],d['yaw_rmse_deg'],
                             *d['gyro_rad_s'],max(d['leg_rad']),max(d['wheel_rad_s'])])
            rows=(v['state_ns']>=start)&(v['state_ns']<end)
            indices={'q':0,'wheel':0}
            for joint in data['joint_names']:
                foot=joint.endswith('_foot_joint')
                field='wheel' if foot else 'q'
                col=indices[field]
                indices[field]+=1
                diff=(v['sim_'+field]-v['real_'+field])[rows,col]
                e=d['wheel_rad_s' if foot else 'leg_rad'][col]
                np.testing.assert_allclose(np.sqrt(np.mean(diff**2)),e,rtol=1e-9)
                jrows.append(keys+[joint,'轮速 rad/s' if foot else '腿位 rad',e,max(abs(diff)),
                                   np.mean(diff),len(diff)])
            if phase=='hold':
                continue
            for j in m['edges'][phase]['joints']:
                fields=[]
                for side in ['real','sim']:
                    item=j[side]
                    fields.extend([status[item['status']],item.get('channel'),item.get('delay_ms'),
                                 *(item.get('interval_ms') or [None,None]),item.get('command_effort_change_nm_at_baseline')])
                pair=j['pair']
                detail=['未验证']+[None]*4
                if pair:
                    detail=[pair['real_minus_sim_ms'],*pair['bracket_ms'],
                            '是' if pair['sample_within_4ms'] else '否','是' if pair['interval_within_4ms'] else '否']
                note='无配对'
                if pair:
                    note='卸力耦合响应，不能认作控制器时延'
                    if (phase=='damping' and j['joint'] in diag['results'][group]['release']
                            and abs(j['real']['command_effort_change_nm_at_baseline']) <
                            diag['results'][group]['release'][j['joint']]['baseline_range_nm']):
                        note='理论力矩变化小于基线峰峰值，排除独立启动结论'
                erows.append(keys+[j['joint'],start/1e9]+fields+detail+[note])
keys=['组别','模型','阶段']
table('分段指标.csv',keys+['相对起身秒','时长秒','IMU帧','反馈帧','倾角RMSE度','倾角峰值绝对偏差度',
    '峰值距段首秒','重力方向夹角RMSE度','俯仰RMSE度','横滚RMSE度','相对航向RMSE度',
    '陀螺X RMSE rad/s','陀螺Y RMSE rad/s','陀螺Z RMSE rad/s','最差腿位RMSE rad','最差轮速RMSE rad/s'],srows)
table('16轴分段误差.csv',keys+['关节','指标','RMSE','峰值绝对误差','均值偏差(仿真减实机)','样本数'],jrows)
table('16轴响应区间.csv',keys+['关节','边界距起身秒']+[s+k for s in ('实机','仿真') for k in
    ('状态','通道','越阈ms','下界ms','上界ms','基线处理论力矩跳变Nm')]+['实机减仿真ms','差值下界ms','差值上界ms',
    '采样点差不超过4ms','差值区间完全在正负4ms内','解释'],erows)
print('rows',len(srows),len(jrows),len(erows))

plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#20384b',
                     'xtick.color':'#475969','ytick.color':'#475969','axes.edgecolor':'#b6c3ce'})
ink='#173449'
colors=['#163545','#b96624','#008779']
fig=plt.figure(figsize=(12.4,8.5),facecolor='white')
grid=fig.add_gridspec(2,2,left=.08,right=.965,top=.842,bottom=.132,height_ratios=[1.05,1],wspace=.24,hspace=.47)
ax=fig.add_subplot(grid[0,:])
left=fig.add_subplot(grid[1,0])
right=fig.add_subplot(grid[1,1])
fig.text(.054,.946,'P30W    |    坐站全过程与卸力后的差异',fontsize=20,weight='bold',color=ink)
fig.text(.055,.904,'A3 同场复查    /    仅起身前初始化一次    /    两个模型使用相同的实机 MIT 指令    /    腹底支撑角取自 A1',fontsize=11,color='#476078')
a=data['results']['A3']
b=(np.asarray(a['phase_board_ns'])-a['anchor_ns'])/1e9
for j,(x,y,text) in enumerate(zip(b,b[1:],['起身','保持','坐下',''])):
    ax.axvspan(x,y,color=['#f2f6f9','#dce9f1','#f2f6f9','#ede8df'][j],lw=0)
    if text:
        ax.text((x+y)/2,5.82,text,ha='center',va='center',fontsize=10,color='#526f84')
for i,(profile,source,label) in enumerate([('factory','real','实机'),('factory','sim','原厂基线'),('support','sim','腹底支撑假设')]):
    with np.load(root/a['models'][profile]['curve']) as raw:
        v=dict(raw)
    t=v['imu_ns']/1e9
    t2=(v['state_ns']-(a['phase_board_ns'][3]-a['anchor_ns']))/1e6
    axis=data['joint_names'].index('FR_calf_joint')
    col=sum(not s.endswith('foot_joint') for s in data['joint_names'][:axis])
    style=dict(c=colors[i],lw=1.85 if i==0 else 1.55,ls=['-','--','-'][i],label=label)
    ax.plot(t,v[source+'_tilt'],**style)
    left.plot(t2,v[source+'_q'][:,col],**style)
ax.legend(loc='upper right',bbox_to_anchor=(1.005,1.19),frameon=False,ncol=3,fontsize=10.5)
ax.set(xlim=(0,b[-1]),ylim=(-.17,6.3),ylabel='机身倾角 (°)',xlabel='距起身指令 (秒)')
ax.set_title('机身倾角',loc='left',pad=10,color=ink,weight='bold')
left.axvline(0,c='#7c8a9d',lw=1)
left.set(xlim=(-50,300),ylabel='右前小腿位置 (rad)',xlabel='距 Kp 归零 (ms)')
part=(t2>=-50)&(t2<300)
ranges=[]
for name in a['models']:
    with np.load(root/a['models'][name]['curve']) as f:
        ranges.extend(f[key][part,col] for key in ['real_q','sim_q'])
left.set_ylim(np.min(ranges)-.012,np.max(ranges)+.01)
left.set_title('卸力后，小腿轨迹仍分离',loc='left',pad=10,color=ink,weight='bold')
for i,profile in enumerate(['real','sim']):
    values=[]
    for key,r in data['results'].items():
        values.append(diag['results'][key]['geometry']['support'][profile]['hold_wheel_range_median_mm'])
    xpos=np.arange(3)+(i-.5)*.33
    right.bar(xpos,values,color=colors[2*i],width=.31,label=['实测角度代入 URDF','支撑仿真'][i])
    for x,y in zip(xpos,values):
        right.text(x,y+.45,f'{y:.2f}',color=colors[2*i],ha='center',fontsize=10)
right.set(ylabel='轮底最高与最低之差 (mm)',xticks=np.arange(3),xticklabels=['A1','A2','A3'],ylim=(0,21.5))
right.set_title('站姿保持段，轮底高度差的中位数',loc='left',pad=10,color=ink,weight='bold')
right.legend(loc="upper center",bbox_to_anchor=(.5,-.105),frameon=False,ncol=2,fontsize=10)
for axis in (ax,left,right):
    axis.grid(axis='y',lw=.6,color='#c5d1db',alpha=.6)
    axis.set_axisbelow(True)
fig.text(.055,.043,'右图按实测姿态、关节角与碰撞几何推算。未测量轮地接触力，柱高不能用作实测离地高度。',size=10,color='#476078')
fig.savefig(root/'坐站与轮底几何.png',dpi=145)
