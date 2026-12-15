"""Diagnostic only. Initialise a fixed oscillator from a historical 1.2 s wheel prefix once."""
from pathlib import Path
import sys,json
import numpy as np
from s2r_contact.history import convert
from .phase import LEGS,WHEELS,MS,TRAIN,TEST,sha,write,require,csv_out,contact
from .phase_predict import triggers,basis
from .phase_score import joined,pieces


def initialize(cfg,t,x):
    require(x.shape==(len(t),4) and t.min()>=.8 and t.max()<2. and len(t)>=55,'only past wheel prefix')
    # Project onto two quadratures, removing the DC term on a non-integer number of cycles.
    h=basis(t,cfg['hz'])[:,:3]
    projected=np.linalg.pinv(h)@x
    coef=np.asarray(cfg['coef'])[:,WHEELS]
    ref=coef[2]-1j*coef[1]
    now=projected[2]-1j*projected[1]
    dot=np.vdot(ref,now)
    require(abs(dot)>1.e-6,'weak prefix')
    return float(np.angle(dot))


def advance(cfg,t,phase):
    return basis(t+phase/(2*np.pi*cfg['hz']),cfg['hz'])@np.asarray(cfg['coef'])


def run(folder,src,raw,prev,out):
    out.mkdir()
    bank=json.loads((folder/'bank.json').read_text())['models']
    inputs=json.loads((src/'inputs.json').read_text())['data']
    write(out/'design.json',dict(model=sha(folder/'bank.json'),code=sha(Path(__file__)),
         anchor=[.8,2.],forecast=2.02,training=TRAIN,scope='conditional prediction only, no onset scoring'))
    report=[];detail=[];prefix=[]
    for n in TRAIN+TEST:
        base=dict(np.load(folder/(n+'_sr9.npz')))
        extra=dict(np.load(folder/(n+'_output.npz')))
        t=base['board']
        kind,age=triggers(t,base['cmd_t'],base['se2'])
        file=prev/inputs[n]['source'] if n.startswith('C') else raw
        require(sha(file)==inputs[n if n.startswith('C') else n+'L']['source_sha256'],'raw source')
        d=convert(file)[0] if n.startswith('C') else dict(np.load(file))
        idx=d['state_board_ns'].searchsorted(t,'right')-1
        host=d['state_host_mono_ns'][idx]
        board=d['state_board_ns'][idx]
        wheel=d['state'][idx][:,WHEELS,1]
        np.testing.assert_array_equal(wheel,base['actual'][:,WHEELS])
        p=dict(sr9=base['predict'],selected=np.load(folder/(n+'_selected.npz'))['predict'],
               wave=extra['wave'],blend=extra['blend'],dc=extra['dc'])
        for j,(a,b) in enumerate(base['edges']):
            label=n+('LR'[j]) if n[0]=='D' else n
            sel=(t>=a+800*MS)&(t<a+2000*MS)
            future=(t>=a+2020*MS)&(t<b-1000*MS)
            groups=np.unique(kind[sel])
            require(len(groups)==1 and groups[0] in bank,'prefix regime')
            key=str(groups[0]);cfg=bank[key]
            elapsed=(t-a)*1e-9
            np.testing.assert_array_equal(elapsed[sel],age[sel])
            lag=host[future].min()-host[sel].max()
            require(lag>0 and board[sel].max()<a+2_000*MS,'arrivals')
            phase=initialize(cfg,elapsed[sel],wheel[sel])
            # Future samples are generated from command age alone. No measured phase reset.
            require((kind[future]==key).all(),'regime changed')
            np.testing.assert_array_equal(elapsed[future],age[future])
            g=advance(cfg,age[future],phase)
            rows={k:v[future] for k,v in p.items()}
            rows['seed']=g
            np.testing.assert_allclose(rows['wave'],advance(cfg,age[future],0.),atol=1.e-12,rtol=0)
            prefix.append(dict(segment=label,model=key,training_source=cfg['source'],n=int(sel.sum()),forecast=len(g),
                     anchor_last=int(board[sel].max()),first_forecast=int(t[future][0]),host_gap_ms=lag/MS,
                     delta_deg=np.degrees(phase),template_hz=cfg['hz']))
            with (out/(label+'.npz')).open('xb') as f:
                np.savez_compressed(f,t=t[future],actual=base['actual'][future],anchor_t=t[sel],
                       anchor_board=board[sel],anchor_wheels=wheel[sel],phase=phase,start=a,**rows)
            for k,x in rows.items():
                horizon=(t[future]-a-2020*MS)*1.e-9
                for name,mask in [('all',horizon>=0),('0_2s',horizon<2),('2_4s',(horizon>=2)&(horizon<4)),
                                  ('4plus',horizon>=4)]:
                    vals=pieces(base['actual'][future][mask],x[mask])
                    tag=dict(source=label,model=k,horizon=name,n=int(sum(mask)))
                    for group,ii in [('leg',LEGS),('wheel',WHEELS)]:
                        report.append(dict(tag,group=group,**joined(vals,ii)))
                    for i,joint in enumerate(contact.NAMES):
                        detail.append(dict(tag,joint=joint,rmse=np.sqrt(vals['mse'][i])))
    csv_out(out/'历史起点.csv',prefix)
    csv_out(out/'预测汇总.csv',report)
    csv_out(out/'预测逐轴.csv',detail)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
