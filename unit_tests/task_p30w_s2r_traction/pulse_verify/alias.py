"""Identifiability stress test. Synthetic pure command steps on the recorded sampling grid."""
import sys,csv
from pathlib import Path
import numpy as np


def run(pulse,here):
    files=sorted(pulse.glob('*.npz'))
    rows=list(csv.DictReader((here/'peak.csv').open()))
    axes=sorted(set(r['joint'] for r in rows))
    known={'sr9':{'hip':4.,'foot':0.,'thigh':0.,'calf':0.},
           'contact':{'hip':4.,'foot':5.5,'thigh':0.,'calf':0.}}
    fit={k:[] for k in known}
    # Pure delay followed by an algebraic instantaneous drive step, no actuator dynamics or response.
    n=np.arange(0,801)*.01
    counts=np.zeros((len(files),len(n)),np.int64)
    fact={}
    for fi,f in enumerate(files):
        x=dict(np.load(f))
        ts=x['elapsed_ms']
        effort=x['effort']
        joints=['FL','RL','FR','RR']
        types=['hip','thigh','calf','foot']
        order=[j+'_'+k+'_joint' for j in joints for k in types]
        assert sorted(order)==axes
        def read(k,field):
            rec={r['joint']:int(r['offset']) for r in rows if r['source']==f.stem and r['model']==k and r['channel']==field}
            return np.array([rec[a] for a in order])
        measured=read('measured','torque')
        assert np.all(measured==measured[0])
        # Step increments project as a weighted histogram of the first sample after the synthetic step.
        def predict(lag):
            j=np.argmax(ts[:,3:]>=lag,axis=1)
            e2=effort**2
            overlap=np.eye(9)[j].T@e2
            return np.argmax(overlap,axis=0)
        fact[f.stem]=int(measured[0])
        for i,lag in enumerate(n):counts[fi,i]=np.sum(predict(lag)==measured)
        for k,delays in known.items():
            model=read(k,'torque')
            target=np.array([delays[a.split('_')[1]] for a in order])
            match=np.array([predict(lag)[j] for j,lag in enumerate(target)])
            fit[k].extend(model==match)
        for k in ['contact','sr9']:
            for ch in ['velocity','torque']:
                delta=(read(k,ch)-read('measured',ch))[3::4]
                print(f.stem,ch,k,delta.tolist())
    print('Measured bins',fact)
    print('Algebraic torque baseline, no physical model',[(k,sum(v),len(v)) for k,v in fit.items()])
    for count in [128,124,120]:
        ok=counts.sum(axis=0)>=count
        print('matches >=',count,'out of',counts.shape[0]*16,'ndelay',sum(ok),
          'ms',[(float(i[0]),float(i[-1])) for i in np.split(n[ok],np.flatnonzero(np.diff(n[ok])>.011)+1) if len(i)])
    with (here/'alias.csv').open('x') as fp:
        writer=csv.writer(fp)
        writer.writerow(['synthetic_lag_ms',*[f.stem for f in files]])
        writer.writerows([[round(lag,2),*v] for lag,v in zip(n,counts.T)])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
