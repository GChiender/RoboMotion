"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('巡检对照.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""

for(const [k,n] of [['lost',2],['won',3],['both',3],['novel',20],['all',100]]){
 document.querySelector('[data-k="'+k+'"]').click()
 if(el('sel').options.length!==n)throw Error(k)
}
let seen=0,base=0,policy=0,flow=true
for(const s of sites){
 el('sel').value=s.site;choose()
 seen++;base+=r.base.ok;policy+=r.policy.ok
 if(el('map').querySelectorAll('polyline').length!==2||!el('title').textContent.includes(s.label))throw Error(s.site)
 for(let t of [0,200,+el('time').max]){
  at(t)
  if(/undefined|NaN/.test(el('map').innerHTML+document.body.innerText))throw Error('values')
 }
 el('bars').firstElementChild.click()
 if(el('hint').textContent.indexOf('°')<0)throw Error('point')
 if(s.first>=0){el('change').click();if(+el('time').value!==s.first)throw Error('change')}
 el('end').click()
 if(el('time').value!==el('time').max)throw Error('end')
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
document.body.textContent='tested-'+[seen,base,policy,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-100-94-95-true' not in html:raise ValueError(html[-260:])
        print(dim,'100 routes, 94 and 95 finished, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
