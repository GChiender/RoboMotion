"""Inventory native unittest outcomes. A loader exception is never an assertion red."""
import json,re
from pathlib import Path

def extract(log):
    home=Path(log.read_text().strip())
    run=json.loads((home/'run.json').read_text())
    output=(home/'stderr.log').read_text()
    total=int(re.findall(r'^Ran (\d+) tests? in ',output,re.M)[-1])
    issues={k:int(n) for k,n in re.findall(r'(failures|errors|skipped)=(\d+)',output)}
    loader=output.count('ERROR: test_vertical (unittest.loader._FailedTest.test_vertical)')
    passed=len(re.findall(r' \.+ ok$',output,re.M))
    fail=issues.get('failures',0)
    errors=issues.get('errors',0)
    skipped=issues.get('skipped',0)
    executed=total-loader-skipped
    assert executed==passed+fail+errors-loader
    assert (run['returncode']==0)==(fail+errors==0)
    if run['phase']=='red':
        assert fail>0 or loader==1
    else:assert executed==passed>0 and not errors and not skipped
    return dict(name=log.stem,phase=run['phase'],ran=total,passed=passed,executed=executed,
      percent=round(passed/executed*100,3) if executed else None,failures=fail,errors=errors,
      skipped=skipped,loader_error=loader,assertion_red=bool(fail),
      evidence=str(home.relative_to(log.parent)),file=run['command'][-2])

def run(root):
    table=[]
    names=[s+str(n) for n in range(1,8) for s in ('red','green')]
    for name in names+['regression_'+n for n in ('own','brake','settle','slip')]:
        r=extract(root/(name+'.log'))
        table.append(r)
        (root/r['evidence']/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(dict(batches=table,
        untested=['independent session','hardware','ground truth contact','real motor lag']),indent=2)+'\n')
    lines=['# 动力学回放验收','',
        '单元与上层回归各自独立计数。第 4 批首次运行缺模块，未计作断言失败。修好入口后原四项通过。第 5 批补充板时正值检查，先出现预期断言失败，再修正并通过。第 7 批检验全组合及逐轴索引的重复、缺失和错位。','',
        '|阶段|通过 / 执行|通过率|断言失败|错误|跳过|原生证据|','|---|---:|---:|---:|---:|---:|---|']
    for r in table:
        rate=str(r['percent'])+'%' if r['percent']!=None else 'N/A'
        lines.append('|{name}|{passed} / {executed}|{rate}|{failures}|{errors}|{skipped}|[输出]({evidence}/stderr.log)|'.format(**r,rate=rate))
    lines+=['','四组最终回归合计 92/92，当前模块 26，制动 17，起算 24，滑移 25。各批原生命令与退出码见同目录 run.json，复验用法见 replay.sh。每次单元测试只检验相应实现，不替代仿真或实机证据。','',
    '仿真执行及证据见[正式报告](正式/报告.md)。S1、S2、S3、S4 见 plan.md，短窗与时钟保护见追加.md，S6、S7 见惯性计划.md、接触复核.md。首轮追加加计时因局部变量重名终止，追加3.err 保留异常，后续更名后重算。垂向时钟收紧前、垂向复核前、轮端复核前均为开发快照，禁止与正式目录的独立动作或仿真次数相加。','',
    '对照以本地原始记录和冻结文件为依据，仅验证离线仿真与数据重算。未覆盖新的独立实录、真实轮地力、真实初始垂速、绝对位置、驱动生效延迟或部署。']
    assert sum(r['passed'] for r in table[-4:])==92
    (root/'验收.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
