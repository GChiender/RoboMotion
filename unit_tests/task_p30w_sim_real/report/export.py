"""Export metrics from a completed study without re-fitting or moving any series."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
data = json.loads((root/"results.json").read_bytes())["results"]
status = dict(estimated="可测",no_quiet_drive_edge="没有单独驱动轮轴的边沿",
              no_quiet_edge="无独立静止指令边沿",preexisting_motion="边沿前已运动",
              ambiguous_command="后续指令重叠",opposite_motion="反向响应",truncated="记录截断",
              no_effective_change="无有效力矩变化",wheel_position_unusable="轮位置不可用")
with (root/"16轴误差与响应区间.csv").open("w",encoding="utf-8-sig",newline="") as f:
    out = csv.writer(f)
    out.writerow(["动作窗口","仿真条件","轴","指标","RMSE","峰值绝对误差","末0.5秒误差中位数(仿真减实机)",
                  "指令板时ns"]+[s+k for s in ("实机","仿真") for k in ("状态","通道","延迟ms","下界ms","上界ms")])
    for label,r in data.items():
        for name,result in r["models"].items():
            file = root/result["curves"]
            if hashlib.sha256(file.read_bytes()).hexdigest()!=result["curves_sha256"]:
                raise ValueError(file)
            with np.load(file) as raw:
                curves = dict(raw)
            responses = {j["joint"]:j for j in result["response"]["joints"]}
            count = dict(q=0,wheel=0)
            for joint,metrics in result["details"]["by_joint"].items():
                wheel = joint.endswith("_foot_joint")
                field = "wheel" if wheel else "q"
                column = count[field]
                count[field] += 1
                error = curves["sim_"+field][:,column]-curves["real_"+field][:,column]
                rms = metrics["dq_rmse_rad_s" if wheel else "q_rmse_rad"]
                if abs(float(np.sqrt(np.mean(error**2)))-rms)>1e-9:
                    raise ValueError((label,joint))
                late = curves["state_ns"] >= curves["state_ns"][-1]-500_000_000
                row = responses[joint]
                fields = [label,name,joint,"速度 rad/s" if wheel else "位置 rad",rms,float(abs(error).max()),
                          float(np.median(error[late])), row["command_ns"]]
                for kind in ("real","sim"):
                    a = row[kind]
                    fields.extend([status.get(a["status"],a["status"]),a.get("channel"),a["delay_ms"],
                                   *(a["interval_ms"] or (None,None))])
                out.writerow(fields)
            if count!={"wheel":4,"q":12}:
                raise ValueError(label)

plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":11,"axes.unicode_minus":False,
                     "text.color":"#102c40","axes.labelcolor":"#375368","axes.edgecolor":"#bacbd4",
                     "xtick.color":"#375368","ytick.color":"#375368"})
fig, axes = plt.subplots(2,2,figsize=(13.6,8.3),facecolor="#f5f8fb")
colors=["#123e5a","#cd7622","#078274"]
for j,(label,candidate,condition) in enumerate([("C-1-6s","support","腹部支撑修正"),
                                               ("原地右转60度_002","tight","收紧摩擦约束")]):
    models = data[label]["models"]
    a,b = [dict(np.load(root/models[k]["curves"])) for k in ["factory",candidate]]
    field = "imu_ns"
    t = a[field]*1e-9
    for i,signal in enumerate(["tilt","yaw"]):
        ax = axes[i,j]
        ax.set_facecolor("white")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#e1e9ed")
        ax.set_axisbelow(True)
        ax.set_xlim(0,t[-1])
        for y,style,key,color in zip([a["real_"+signal],a["sim_"+signal],b["sim_"+signal]],
                                   ["-","--","-"],["实机","原厂模型",condition],colors):
            ax.plot(t,y,style,label=key,lw=1.9,color=color)
        ax.set_ylabel(["机身倾角 (°)","相对航向角 (°)"][i])
        if i==1:
            ax.set_xlabel("距起身指令边沿 (秒)" if j==0 else "距起转参考帧 (秒)")
        if j:
            stop = models[candidate]["summary"]["zero_s"]
            ax.axvline(stop,color="#762e4f",linestyle=":",lw=1.5)
            ax.text(stop-.18,.9 if i==0 else .85,"板端回零",color="#762e4f",ha="right",
                    transform=ax.get_xaxis_transform(),fontsize=10)
        if not i:
            ax.set_title(["起身前 6 秒  /  C 场","原地右转 60°  /  C 场第 2 次"][j],loc="left",
                         fontsize=14,fontweight="bold",pad=34)
            ax.legend(loc="lower left",ncol=3,frameon=False,bbox_to_anchor=(0.,1),borderaxespad=0.,fontsize=10)
fig.text(.066,.943,"P30W    同段 MIT 指令下的实机与仿真",fontsize=20,fontweight="bold")
fig.text(.066,.894,"起身与转向分别检验不同假设。各段仅用实测初态初始化一次，按主板发布时间比较。",fontsize=12)
fig.subplots_adjust(left=.076,right=.976,top=.772,bottom=.13,wspace=.18,hspace=.23)
fig.text(.066,.036,"左图只取指令缺口前的连续区间。右图以左转为正，机身在仿真中倾斜超过 40°，即使末角接近也无法通过。",fontsize=10,color="#395a70")
fig.savefig(root/"起身与右转对照.png",dpi=135)
