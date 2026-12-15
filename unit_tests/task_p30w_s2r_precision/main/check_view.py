"""Local interactive test of all 80 choices and the three simultaneous trajectories."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('巡检三组.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
if(el('site').value!=='P42'||!el('zero').innerText.includes('位移保护')||!el('angle').innerText.includes('已返航'))throw Error('default')
let complete=[0,0,0],scenes=0,flow=true,newCount=0
for(const key of Object.keys(maps)){
 el('site').value=key;el('site').onchange()
 if(current.length!==3)throw Error(key)
 for(const [i,r] of current.entries()){
  const slot=el(ids[i])
  if(r.site!==key||r.angle!==i||!reason[r.reason]||!slot.innerText.includes(reason[r.reason]))throw Error(key+' end '+r.reason)
  if(!slot.innerText.includes(r.acks.length+' / '+r.total))throw Error(key+' steps')
  if(!slot.innerText.includes('已拍 '+r.panels.length+' 站，已签收 '+r.panels.filter(v=>v[2]!==null).length))throw Error(key+' photos')
  if(+r.site.slice(1)>=91)newCount+=r.ok
  else complete[i]+=r.ok
  scenes++
 }
 for(const t of [0,splitAt??400,1000,+el('time').max]){
  el('time').value=t;el('time').oninput()
  for(const id of ids)if(/undefined|NaN/.test(el(id).innerHTML)||el(id).querySelectorAll('circle').length!==5)throw Error('pose')
 }
 if(splitAt!==null){el('split').click();if(+el('time').value!==splitAt)throw Error('stop')}
 el('finish').click()
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
for(const b of document.querySelectorAll('[data-id]')){b.click();if(b.dataset.id!==el('site').value)throw Error('jump')}
document.body.textContent='tested-'+[scenes,...complete,newCount,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-240-63-64-64-30-true' not in html:raise ValueError(html[-260:])
        print(dim,'240 traces checked. Original 63, lens 64, drag 64, additional 30. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
