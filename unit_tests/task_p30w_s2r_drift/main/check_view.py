"""Check the local chart and all selection changes in Chromium without a server."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('滑移复核.html')
test="""
if(track.site!=='P82'||track.group!=='持续检查'||!el('verdict').innerText.includes('提前挂起'))throw Error('default')
let timely=0,late=0,missed=0,flow=true
for (const q of runs){
 pick(q.site,q.model,q.kind,q.group)
 if(track!==q)throw Error('wrong run')
 if(q.alarm===null)missed++
 else if(q.alarm>=q.cross)late++
 else timely++
 el('peak').click()
 if(Math.abs(parseFloat(el('actual').innerText)-q.peak)>.006)throw Error('max')
 el('action').click()
 if(+el('scrub').value!==(q.alarm??q.release))throw Error('event')
 for(const d of [0,el('scrub').max]){
  el('scrub').value=d;draw()
  if(/undefined|NaN/.test(el('graph').innerHTML+el('report').innerText+el('actual').innerText))throw Error('invalid')
 }
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
document.body.textContent='tested-'+[runs.length,timely,late,missed,flow].join('-')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
             '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=60,check=True).stdout
        if b'tested-52-42-1-9-true' not in html:raise ValueError(html[-240:])
        print(wh,'52 traces, 42 early alarms, 1 late alarm, 9 false releases')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1200,1160','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
