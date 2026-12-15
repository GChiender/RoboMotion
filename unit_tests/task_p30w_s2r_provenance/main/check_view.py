"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('定位复核.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
if(!el('cases').textContent.includes('晚 240 ms'))throw Error('late credit')
let ok=0,n=0,flow=true
for(const s of el('scene').options)for(const m of el('method').options)for(const k of el('policy').options){
 el('scene').value=s.value;el('method').value=m.value;el('policy').value=k.value;choose()
 n++;ok+=r.ok
 for(const t of [0,r.release,r.veto||0,+el('time').max]){
 at(t)
 if(/undefined|NaN/.test(el('plot').innerHTML+el('read').innerText)||el('plot').querySelectorAll('polyline').length!=2||r.ok===r.issued)throw Error('plot')
 }
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
 el('when').click();if(+el('time').value!==r.release)throw Error('release')
 if(r.veto!=null){el('alarm').click();if(+el('time').value!==r.veto)throw Error('veto')}
}
for(const s of sites){
 const b=[...el('pick').children].find(b=>b.textContent===s.site)
 b.click()
 if(!el('detail').innerText.includes(s.label)||!el('detail').innerText.includes(reason[s.reason]))throw Error(s.site)
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
el('issues').click()
document.body.textContent='tested-'+[n,ok,sites.length,el('pick').children.length,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-16-11-80-7-true' not in html:raise ValueError(html[-260:])
        print(dim,'16 case curves, 80 layouts, 7 holds. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
