"""Summarize saved, immutable support diagnostic arrays."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from .contact import LEGS, FIELDS


def export(out):
    def read(name):return json.loads((out/name).read_text())
    def sha(name):return hashlib.sha256((out/name).read_bytes()).hexdigest()
    info=read('results.json')
    stationary=read('static.json')
    assert sha('frozen.json')==info['frozen_sha256']
    assert sha('static_frozen.json')==stationary['frozen_sha256']
    lines=[]
    with (out/'逐轮对齐.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['组','方向','轮','仿真有载率','仿真力矩判定率','实测力矩判定率','实测MIT判定率','实测几何判定率',
            '实测分歧率','静立旋转后分歧率','实测力矩主频Hz','仿真力矩主频Hz','窗心跨度s','准静力相位变化°','MIT相位变化°',
            '高度相位变化°','轮速相位变化°','小腿effort相位变化°','仿真准静力对真实法向载荷相位变化°'])
        for label in ('first','second'):
            assert sha(label+'.npz')==info[label]['sha256']
            for side in ('CCW','CW'):
                r=info[label]['comparison'][side]
                cfg=stationary[label]['direction'][side]
                for i,k in enumerate(LEGS):
                    s=r[k]
                    ph=s['balance']['analog_phase']
                    writer.writerow([label,side,k,s['sim_support'],s['balance']['sim'],s['balance']['real'],s['command']['real'],
                        s['gap']['real'],s['real_voted']['unknown'],cfg['fit']['unknown'][i],ph['hz_a'],ph['hz_b'],ph['span_s'],
                        ph['advance_deg'],s['command']['analog_phase']['advance_deg'],s['gap']['analog_phase']['advance_deg'],
                        s['velocity_phase']['advance_deg'],s['effort_phase']['advance_deg'],s['balance']['simulation_phase_check']['advance_deg']])
                    if label=='second':
                        p=s['real_voted']['unknown']
                        lines.append(f"|{'左转' if side=='CCW' else '右转'}|{k}|{ph['hz_a']:.3f}|{ph['hz_b']:.3f}|{ph['advance_deg']:+.1f}|{s['velocity_phase']['advance_deg']:+.1f}|{p:.1%}|{cfg['fit']['unknown'][i]:.1%}|")
    with (out/'仿真评分.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['组','方向','支持阈值N','方法','轮','tp','tn','fp','fn','precision','recall','specificity','ba','coverage'])
        for label in ('first','second'):
            for side,d in info[label]['validation'].items():
                for n,methods in d.items():
                    for method,results in methods.items():
                        for leg,m in results.items():
                            writer.writerow([label,side,n,method,leg,*[m[k] for k in ('tp','tn','fp','fn','precision','recall','specificity','ba','coverage')]])
    return lines


if __name__=='__main__':print(*export(Path(sys.argv[1])),sep='\n')
