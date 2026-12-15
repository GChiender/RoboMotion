"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('巡检复核.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
let n=0,okN=0,done=0,k=0,flow=true
el('failed').click()
if(list.length!==7)throw Error('bad list')
el('all').click()
for(const item of list){
 el('scene').value=item.id;show();n++;okN+=item.ok;done+=item.ack.length
 if(item.id!==site.id||el('chips').children.length!==3||!el('notice').innerText)throw Error(item.id)
 for(const j of [0,Math.floor(site.curve.length/2),site.curve.length-1]){
   el('time').value=j;draw()
   if(/NaN|undefined/.test(el('map').innerHTML+el('progress').innerText))throw Error('curve')
 }
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
for(let t=0;t<4;t++)for(const v of ['hold','replay','first']){
 el('event').value=t;el('variant').value=v;turn();k++
 if(el('axes').children.length!==16||/NaN|undefined/.test(el('plot').innerHTML+el('compare').innerText))throw Error('axes')
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
document.body.textContent='tested-'+[n,okN,done,k,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-124-117-2667-12-true' not in html:raise ValueError(html[-260:])
        print(dim,'124 layouts, 117 complete, 2667 steps, 12 comparisons, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
