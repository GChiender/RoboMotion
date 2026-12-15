"""Offline viewer rebuilt solely from the local CSV evidence and recorded samples."""
from pathlib import Path
from .checkpoint import *
def render(src):
    curves={}
    for x in read(src/'制动/时序.csv'):
        curves.setdefault(x['site']+'_'+x['mode'],{}).setdefault(x['arm'],[]).append(
        [round(float(x[k]),5) for k in ('planar','body_left','center_left','FL_mean_N','FR_mean_N','RL_mean_N','RR_mean_N')])
    with np.load(src/'整段/实测轨迹.npz',allow_pickle=False) as z:
        samples={k:z[k].round(6).tolist() for k in z.files if not k.endswith('target')}
    d=dict(curves=curves,brakes=read(src/'制动/配对.csv'),real=read(src/'整段/实测对照.csv'),
           jobs=read(src/'评估/工单.csv'),samples=samples,names={})
    for x in read(src/'整段/分轴.csv'):
        if x['arm']=='factory' and x['signal']!='target':
            d['names'].setdefault(x['signal'],[])
            if x['axis'] not in d['names'][x['signal']]:d['names'][x['signal']].append(x['axis'])
    return Path(__file__).with_name('viewer.html').read_text().replace('__INPUT__',
      json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
if __name__=='__main__':
    path=HERE/'制动复核.html'
    text=render(Path(sys.argv[1]))
    if path.exists():require(path.read_text()==text,'changed')
    else:
        with path.open('x') as f:f.write(text)
    print(path)
