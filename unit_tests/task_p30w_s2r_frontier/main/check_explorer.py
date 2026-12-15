"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('接近校时.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
let n=0,count=0,flow=true
el('failed').click()
if(sites.join()!=='P04,P11,P46,P69')throw Error('filters')
el('failed').click()
for(const k of ['new','other','past']){
 el('tab-'+k).click()
 if(key!==k||sites.length!==(k==='past'?124:32))throw Error('cohort')
 for(const s of sites){
  pick(s)
  if(el('steps').textContent!==chosen.progress.length+' / '+chosen.tasks)throw Error('receipts')
  if(el('line').points.length!==chosen.track.length)throw Error('last')
  n++;count+=chosen.ok
  for(const b of el('worst').querySelectorAll('button'))b.click()
  show(0)
  if(el('line').points.length!==1||/NaN|undefined/.test(el('map').innerHTML+el('reason').innerText+el('worst').innerText))throw Error(s)
  flow=flow&&document.documentElement.scrollWidth<=innerWidth
 }
}
el('next').click();el('prev').click();el('play').click();el('play').click()
document.body.textContent='checked-'+[n,count,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','768,920','390,844','320,760'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'checked-188-184-true' not in html:raise ValueError(html[-260:])
        print(dim,'156 layouts, 188 traces, 184 completions, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
