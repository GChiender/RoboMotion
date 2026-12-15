"""Deterministic short reader's report from the matched triplets."""
NAME={'base':'原始','long':'固定 12 拍','split':'首拍分支'}
PHASE={'pilot':'先导','extension':'扩展','all':'全量'}
KIND={'avoid_clear':'空场','avoid_left':'左侧','avoid_right':'右侧'}


def changed(rows,reference):
    if (reference not in ('long','base') or
            len(rows)!=len({(v['site'],v['kind']) for v in rows})):
        raise ValueError('non-unique or invalid comparison')
    restored=[v for v in rows if v[reference+'_passed']<v['split_passed']]
    lost=[v for v in rows if v[reference+'_passed']>v['split_passed']]
    return restored,lost


def cases(rows):
    return '、'.join(v['site']+' '+KIND[v['kind']] for v in rows) or '无'


def render(proof,rows,groups,details):
    all_cases=proof['all']
    more=proof['extension']
    out=['# 首拍分支复核 32 图的 96 条标准任务','',
        f"首拍分支通过 {all_cases['split_passed']}/96 条，{all_cases['split_all_three']}/32 图的三项均通过。"
        f"其中新积分的 28 图通过 {more['split_passed']}/84 条，{more['split_all_three']}/28 图三项均通过。"
        "复用先导中的 12 条首拍分支，排除固定 6 拍对照。全部是既有标准图的离线回归，未接真机。",'',
        '| 范围 | 方案 | 任务通过 | 三项全过图数 | 签收 | 余转峰值中位数 | 最差峰值 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for k,label in PHASE.items():
        a=proof[k]
        for m,title in NAME.items():
            out.append(f"| {label} | {title} | {a[m+'_passed']}/{a['n']} | {a[m+'_all_three']}/{a['sites']} | "
                       f"{a[m+'_signed']}/{a['steps']} | {a[m+'_median_peak_deg']:.4f}° | {a[m+'_max_peak_deg']:.4f}° |")
    out.extend(['','## 整条任务的改善和回退',''])
    for m in ('base','long'):
        gains,losses=changed(rows,m)
        if (len(gains),len(losses))!=(all_cases['saved_'+m],all_cases['lost_'+m]):
            raise ValueError('inconsistent gains')
        out.append(f"- 相对{NAME[m]}恢复 {len(gains)} 条（{cases(gains)}），回退 {len(losses)} 条（{cases(losses)}）。"
                   f"96 条中 {all_cases[m+'_worse_peak']} 条的余转峰值增大。逐对峰值差中位数为 {all_cases[m+'_median_delta_deg']:+.4f}°。")
    out.extend(['','| 条件 | 原始通过 | 固定 12 拍通过 | 首拍分支通过 | 首拍分支签收 |',
                '|---|---:|---:|---:|---:|'])
    for a in groups:
        if a['phase']=='all' and a['condition'] in KIND:
            out.append(f"| {KIND[a['condition']]} | {a['base_passed']}/{a['n']} | {a['long_passed']}/{a['n']} | "
                       f"{a['split_passed']}/{a['n']} | {a['split_signed']}/{a['steps']} |")
    if details:
        out.extend(['','## 保留的未通过任务',''])
        for hit in details:
            if hit['mode']!='split':continue
            msg=f"- {hit['site']} {KIND[hit['kind']]}第 {hit['step']} 站，记录原因为 `{hit['reason']}`。"
            if hit['observed']:
                msg+=f"监视航向上界 {hit['watch_peak_deg']:.5f}°。"
                if hit['arrival_bound_deg'] is not None:
                    msg+=f"到点角度上界 {hit['arrival_bound_deg']:.5f}°。"
            out.append(msg)
        out.extend(['','失败停点.csv 对每条未通过任务保留三个版本在同一站的复核。未到该站记为未观测。'])
    else:
        out.extend(['','本次首拍分支未出现未通过的任务。'])
    out.extend(['','## 复核口径','',
        '每图包括空场、左侧接近、右侧接近。三项全过要求三个不同条件均满足原有标准。签收为被接受的唯一任务步骤数。余转峰值按每次连续零指令区间归零后第一帧起算，取每条任务最大绝对偏航变化。监视航向上界来自独立深度帧拟合与不确定度，和余转峰值分开计量。中止任务只统计实际观测区间，不能把提前中止造成的低峰值解释为改善。','',
        f"首拍分支共选 6 拍 {all_cases['short_count']} 次、12 拍 {all_cases['long_count']} 次，修改腿目标 {all_cases['edits']} 拍。"
        f"路口拦停标志有效时修改 {all_cases['blocked']} 拍，进入复核后修改 {all_cases['review']} 拍。"
        '沿用先导的 0.025 rad/s 分界与原始门限，仅用已到达的陀螺、轮轴反馈、归零标志和腿目标选择过渡。判定时不读仿真真值或场景编号。模型权重、时限、调度和停看均未修改。','',
        '已核对首次改变之前的状态、扭矩和指令，按真实送达时钟复原关节目标和轮端，重算路口时序、签收和物理评分。'
        '旧版 96 对来自已封存的 reentry/brake。先导与扩展均见过原始轨迹，不能作为新场地盲验，也不能根据整段结果推断单站因果。','',
        '逐任务.csv 的 source 相对于 task_p30w_s2r_earlystop，逐图.csv 汇总三项是否均通过，分组.csv 单列先导、扩展及三种条件。'
        '在工程根执行 `bash unit_tests/task_p30w_s2r_earlystop/split/replay.sh verify` 可从保留数据复算表格与本报告。',''])
    return '\n'.join(out)
