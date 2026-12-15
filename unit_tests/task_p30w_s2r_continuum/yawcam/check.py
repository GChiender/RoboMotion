"""Check all primary conditions and counterexamples in the published tables."""
from pathlib import Path
import csv,json,re,hashlib,sys
here=Path(__file__).resolve().parent
base=here/'正式'
def read(n):
    with (base/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def test_results(tag,expected):
    path=Path((here/(tag+'.log')).read_text().strip())
    assert path.is_relative_to(here/'unit_tests')
    state=json.loads((path/'run.json').read_text())
    text=(path/'stderr.log').read_text()
    ok=expected>0
    assert (state['returncode']==0)==ok and re.search(rf'Ran {abs(expected)} tests? in ',text)
    if ok:assert text.endswith('OK\n')
    else:assert 'AssertionError' in text and 'errors=' not in text and 'ImportError' not in text
    return dict(path=str(path.relative_to(here)),tests=abs(expected),phase=state['phase'],success=ok,sha256=digest(path/'stderr.log'))
def check():
    tests={tag:test_results(tag,num) for tag,num in [('ours_final',36),('previous',25),('ground',9),('cam',22)]}
    for i,n in enumerate([5,10,6,10,5],1):
        tests['red'+str(i)]=test_results('red'+str(i),-n)
        tests['green'+str(i)]=test_results('green'+str(i),n)
    a=read('主窗')
    assert len(a)==26 and sum(v['status']=='ok' for v in a)==25
    assert [r['key'] for r in a if r['status']!='ok']==['D10']
    d=[x for x in a if x['key']=='D9']
    assert len(d)==2 and all(2.75<float(r['overshoot'])<2.82 and r['pair_sim']==r['series_sim']=='5' for r in d)
    assert all(abs(float(r['real'])-float(r['gyro']))<.0085 for r in a)
    counts={}
    for group in ('同窗','同点'):
        v=[r for r in read(group) if r.get('window','minus1_3')=='minus1_3' and r['status']=='ok' and r['shift']=='0']
        assert len(v)==25
        counts[group]=[sum(float(r[k])>0 for r in v) for k in ('sim_margin','yaw_margin')]
    assert counts=={'同窗':[21,12],'同点':[22,17]}
    x=read('亮度')
    assert [int(r['tracks']) for r in x if r['key']=='D10' and r['camera']=='video0']==[4,64,48]
    assert [float(r['sim_margin'])>0 for r in x if r['key']=='D9' and r['camera']=='video2']==[True,False,False]
    assert len(set(r['sha256'] for r in read('图像')))==130
    assert len(read('轮轴'))==1040
    assert [r['key'] for r in read('回放') if r['status']=='aborted']==['C14','C15','C17','C18']
    return dict(unit=dict(passed=36,executed=36,rate=1,failures=0,errors=0,skips=0),
               regression=dict(passed=56,executed=56,rate=1,failures=0,errors=0,skips=0),
               tests=tests,device=False,online=False,training=False,independent=False,primary=26,usable=25,jpegs=130,
               episodes=13,imu_favored=counts,final_files={p.name:digest(p) for p in sorted(base.iterdir())})
if __name__=='__main__':
    out=check()
    if len(sys.argv)>1:
        with (here/'summary.json').open('x') as f:print(json.dumps(out,ensure_ascii=False,indent=2),file=f)
    assert out==json.loads((here/'summary.json').read_text())
    print('MATCH tables and tests')
