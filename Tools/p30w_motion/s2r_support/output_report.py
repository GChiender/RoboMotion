import csv
from s2r_response.drive_read import NAMES


def report(dest):
    with (dest/'对照.csv').open(encoding='utf-8-sig') as f:
        data={(r['key'],r['phase'],r['axis'],r['model']):r for r in csv.DictReader(f)}
    def line(key,phase,axis,label):
        a=[data[key,phase,axis,s] for s in ('raw','scaled','five','prior','history')]
        return '| '+label+' | '+' | '.join(f"{float(r['rmse']):.4f}" for r in a)+' |'
    headline="""| 区间 | 原始 PD | 轮读数减半 | 5 ms 配对 | 旧三项 | 新读数 |
|---|---:|---:|---:|---:|---:|"""
    rows=[line('D12',phase,axis,label+' '+group) for phase,label in
          [('all','全段'),('first400','前 400 ms'),('first4','前 4 s')] for axis,group in
          [('leg','腿'),('wheel','轮'),('RR','右后腿')]]
    axes=[line('D12','all',axis,axis[:-6]) for axis in NAMES]
    slower=[line(k,'all',axis,k+' '+group) for k in ('CL2','CL3','CR1','CR2')
            for axis,group in [('leg','腿'),('wheel','轮')]]
    return """# 自主 SR9 仍无法复现真实力矩回读

**保持原动力学和策略，暂不采用新读数模型作为自主仿真的校准结果。** 在历史 D12 连续四转，腿部读数 RMSE 从旧三项 20.9723 到新模型 20.9469，仅下降约 0.12%。轮轴从 1.8622 升至 1.8642。新模型相对原始 PD 的腿部峰值反而由 119.77 升到 133.14。开场四秒腿部误差也大于原始值。

[实测状态下的条件拟合](../../torque/正式/报告.md)使用本次动作实机 q、dq 和实机 MIT，能解释回读字段。本轮用仿真自身生成的三个字段。D 全段实测腿部读数 RMS 为 22.79，新模型输出 24.80，逐帧误差仍达 20.95。波动量级接近不能代表动作时序已匹配。轮轴按报告倍率减半，也仍有 +0.658 的平均偏差。

## 可比条件

- 本台 P30W-C0-HW0D3，沿用冻结的 C 读数参数，C 四段低速与 D12 均为历史开发。SR9 使用开场前状态、原厂策略和实录的 SE2 指令，之后用自身物理状态闭环。未重选模型、调整命令或改变动力学。完整 238,000 步仿真状态与策略 MIT 的摘要逐段匹配已有基线。见[来源](来源.csv)。
- 真机状态和 MIT 的数值在生成预测后用于核验和计分。仅抽样时借用实测板时，对状态取当时已有的最新 0.5 ms 仿真步。仿真 MIT 按真实消息发送时标取已有的最近 10 ms 输出。模拟首条命令之前的板时无可用目标，跳过。每段前 64 帧保留为读数模型前史，D 首个计分帧距开场约 130 ms。五段共 59,130 帧，D 为 26,036 帧。开场 400 ms 和 4 秒均从原始开场算，重叠片段不可相加。
- 原始 PD 来自 MuJoCo 执行器广义力。按实际 0.5 ms 步的状态、原始策略 MIT、四髋 4 ms 其余 0 ms 的执行设置，独立复算限幅 PD，所有计分帧逐项一致。轮读数减半只改输出列。5 ms 配对按虚拟消息和当前模拟状态套用历史规则，腿 1 轮 0.5。旧三项和新读数直接加载 C 系数，模型预测另用逐帧算法交叉检查。仿真没有任何 12 个腿轴 q 与 dq 全部保持的帧，未注入实测中的保持或重复。全部误差单位为回读 effort 的名义 N·m，不代表独立轴端扭矩。

## 真实 D12 与仿真逐帧差异

""" + headline+'\n'+'\n'.join(rows) + """

只把虚拟 MIT 的发布时刻变为从首条模拟命令开始的 2 ms 均匀网格，D 新模型的腿、轮 RMSE 变为 21.0012 和 1.8450。原网格和均匀网格的新读数彼此相差 1.0941 和 0.2146 RMS。见[时标敏感性](相位.csv)。该结果未用于选择更有利的格点。

## D12 全程各轴

""" + headline+'\n'+'\n'.join(axes) + """

## C 低速段复核

""" + headline+'\n'+'\n'.join(slower) + """

[逐项数据](对照.csv)包含所有区间和分秒记录，n 为轴帧数，bias 为预测减实测。前后左右按原始关节名称对位。后续优先核对自主策略与真实目标的相位、独立接地和轴端时标。仅离线。执行上级 replay.sh verify 可重新积分并核对文件。
"""
