from pathlib import Path
import tempfile,subprocess,sys
from s2r_horizon.optic_extract import f,verify
base=Path(sys.argv[1])
verify(base)
with tempfile.TemporaryDirectory() as tmp:
    z=Path(tmp)
    for tag in ['D1','D2']:
        for mod in ['extract','score']:
            subprocess.run([sys.executable,'-B','-m','s2r_horizon.optic_'+mod,tmp,tag],check=True)
    subprocess.run([sys.executable,'-B','-m','s2r_horizon.optic_leg',tmp,str(z/'轮腿')],check=True)
    subprocess.run([sys.executable,'-B','-m','s2r_horizon.optic_axis',tmp],check=True)
    for mod in ["check","plot"]:
        subprocess.run([sys.executable,"-B","-m","s2r_horizon.optic_"+mod,tmp],check=True)
    paths=[p.relative_to(z) for p in z.rglob('*') if p.is_file()]
    for p in paths:
        if f.digest(z/p)!=f.digest(base/p):raise ValueError(str(p))
    print(len(paths),'files identical')
