"""Build only the preview file next to this script and exercise the V702 preflight evidence."""
from pathlib import Path
from s2r_unified.atlas import render,read,digest
import json,re

here=Path(__file__).resolve().parent
root=here.parent/'预检'
page=here/'预检.html'
html=render(root)
page.write_text(html)
doc=json.loads(re.search(r'id="archive">(.+?)</script>',html).group(1))
assert doc['order']==[[r['site'],r['profile']] for r in read(root,'巡检/执行')]
assert len(doc['order'])==12 and list(doc['items'])==['V702']
assert page.read_text()==render(root)
runs=doc['items']['V702']['runs']
assert runs['odd']['status']=='miss' and runs['clean']['status']=='done'
assert runs['native']['timeline'][7][5:9]==[-1,-1,-1,1]
assert len(runs['cycle']['jpeg']['times'])==10
assert runs['cycle']['timeline'][(8540-runs['cycle']['begin'])//20][7:9]==[3,1]
print('MATCH 12',digest(page))
