"""Resume archive from the signed-off local index. Does not contact DSM."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import backup as a
version='dae94b91a2f54f39fe95c2d01a71d182e5d175a94f95ed1dca6967d92abc6fbf'
folder=a.ar.checked(a.ROOT/'仿真增量'/version)
index=a.ar.regular(folder/'仿真索引.json')
a.check(a.ar.checksum(index)=='85eb3d92e51bb66e784605ca2bc592d9bd92a49d1ab115a9a22970f1947c303a','manifest')
files=json.loads(index.read_text())['files']
rows=a.sim_rows(folder)
a.check(a.attest(rows)==json.loads((folder/'待传清单.json').read_text()),'interrupted plan changed')
if not (folder/'本地只增回读.json').exists():a.preview(folder,rows)
a.audited(folder,rows)
text=[f'# P30W 仿真索引 {a.ID}',f'实机数据库批次 `{a.RUN}`，设备 `{a.DEVICE}`。共 {len(files)} 个源文件。',
      '此索引只核实文件和版本，模型精度见各项独立验收报告。','[本批索引](../../本批索引.md) · [冻结版本与 SHA256](仿真索引.json)','']
text.extend(f"- [{f['source']}](<../../../{f['source']}>)" for f in files)
a.publish_file(folder/'仿真索引.md',lambda fp:fp.write(('\n'.join(text)+'\n').encode()))
print('仿真版本',version,len(files),'个源文件',len(rows)-1,'个唯一对象')
