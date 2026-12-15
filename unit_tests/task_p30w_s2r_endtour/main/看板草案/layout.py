"""Exercise dense layouts and the cut branch. UI placeholders only, not trial data."""
from pathlib import Path
import json,copy
r=Path(__file__).resolve().parent
page=(r/'验收.html').read_text()
begin='<script type="application/json" id="payload">'
a,b=page.split(begin)
block,c=b.split('</script>',1)
ctx=json.loads(block)
items=ctx['scenes']
ref,other=items
for k in range(701,733):
 test=copy.deepcopy(ref)
 test.update(arm='full',site='V'+str(k),horizon_ms=1200000,slack_ms=test['slack_ms']+300000)
 test['label']='仅布局压力测试 · 非试验记录'
 if k%3==0:test.update(old_reason='image_deadline',old_complete=1)
 items.append(test)
cut=copy.deepcopy(items[9])
cut.update(arm='cut',outcome='image_deadline',fault_ms=652000,zero_ms=50,quiet_ms=100,travel_mm=10,complete=1)
items.append(cut)
ctx['clock']=[dict(name='all',pairs=100,late=0,p95=100000000,maximum=150000000)]
(r/'占位样本_不作实测.html').write_text(a.replace('长程返航对照','占位 · 仅测试布局')+begin+json.dumps(ctx,ensure_ascii=False)+'</script>'+c)
