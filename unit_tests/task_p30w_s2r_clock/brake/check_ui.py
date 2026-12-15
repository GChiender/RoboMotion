"""Load an instrumented local copy in headless Chromium and test every drilldown without a web server."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,subprocess
HERE=Path(__file__).resolve().parent
proof="""
function ck(cond){if(!cond)throw Error('mismatch')}
ck(document.querySelectorAll('button').length===60);
let count=0,again=0,late=0;
for(const code of ids){
  document.querySelector('[data-id="'+code+'"]').click();
  for(const m of ['sr9','fit1'])for(const f of ['pair_loss','gpt']){
    el('model').value=m;el('model').onchange();
    el('mode').value=f;el('mode').onchange();
    ck(el('title').textContent.startsWith(code));
    ck(el('map').querySelectorAll('circle').length===4);
    ck(el('chart').querySelectorAll('polyline').length===2);
    const refs=data.runs.filter(r=>r.id===code&&r.model===m&&r.mode===f);
    let rows=el('events').querySelectorAll('tbody tr');
    ck(rows.length===2);
    rows.forEach((row,i)=>{ck(row.cells[2].textContent===refs[i].extent_mm.toFixed(2));count++});
    if(el('warning').textContent.includes('又超线'))again++;
    if(el('warning').textContent.includes('最后一拍'))late++;
  }
}
ck(count===480&&again===7&&late===4);
for(let key of ['over','again','end','all']){
 el('filter').value=key;el('filter').onchange();
 ck(document.querySelectorAll('button').length===(key==='all'?60:ids.filter(id=>flags(id)[key]).length));
 if(key==='over')ck(document.querySelectorAll('button').length===6)
}
el('term').value='P23';el('term').oninput();ck(document.querySelectorAll('button').length===1);
el('term').value='unfindable';el('term').oninput();ck(el('panel').hidden);
el('term').value='';el('term').oninput();ck(!el('panel').hidden);
document.title='checked-480';
"""
with TemporaryDirectory() as d:
    f=Path(d)/'check.html'
    doc=(HERE/'巡检60图.html').read_text()
    f.write_text(doc.replace('</script>',proof+'</script>'))
    res=subprocess.run([sys.argv[1],'--headless','--disable-gpu','--disable-background-networking','--no-first-run',
        '--user-data-dir='+d+'/profile','--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=45)
    if b'<title>checked-480</title>' not in res.stdout:raise ValueError(res.stderr[-200:])
    print('60 sites, 240 panels, 480 rows, 7 repeat pairs, 4 last-frame pairs, search and filters passed')
