"""Historical timing, multiple endings. Retain every protection failure as a row."""
from itertools import product
from core_v03.controller import MID,DT,TURNS
from measure import ROOT
import sys
from carry import study
import reentry

def one(args):
    label,k=args
    via,law=label.split('_')
    reentry.Recover.law=law
    r=reentry.run((via,k))
    r['name']=label
    return r

if __name__=='__main__':
    if sys.argv[2]=='extend':
        labels=['all-full_resume','stride-full_resume']
        keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4,5,6,7,8,9,10,11,12,13)for n in range(150,174)]
    elif sys.argv[2]=='angle':
        labels=[a+'_'+b for a in ('all-full','stride-full') for b in ('resume','coastpi','coastgait','coastfast','coast2fast')]
        keys=[('step',mu,-1.3,n,g,1,150)for mu in (.9,.7,.5)for g in (2,3) for n in (150,155,157,161,168,170,172)]
    study(ROOT/sys.argv[1],labels,keys,one)
