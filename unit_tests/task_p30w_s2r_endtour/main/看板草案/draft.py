from pathlib import Path
import csv,sys,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[3]/'Tools/p30w_motion/s2r_endtour'))
import view
dest=root/'评估'
dest.mkdir(exist_ok=True)
groups=[json.loads((root.parent/'逐场'/('legacy_V'+k+'.json')).read_bytes()) for k in ('708','702')]
for name,a,b in zip(['场景','工单','站点','逐轴','相机','轨迹','交接'],*groups,strict=True):
 with (dest/(name+'.csv')).open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(a[0]))
  writer.writeheader()
  writer.writerows(a+b)
page=view.render(root)
assert page==view.render(root)
(root/'验收.html').write_text(page)
