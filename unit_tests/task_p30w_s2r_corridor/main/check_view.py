"""Check the local chart and all selection changes in Chromium without a server."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('视场巡检.html')
test="""
if(el('site').value!=='P24'||!el('zero').innerText.includes('预热定位不足')||!el('angle').innerText.includes('已返航'))throw Error('example')
let n=0,left=0,right=0,fit=0,flow=true
for(const key of Object.keys(maps)){
 for(const model of ['sr9','fit1']){
  if(!runs.some(r=>r.site===key&&r.model===model))continue
  pick(key,model)
  if(current.length!==2||current.some(r=>r.site!==key||r.model!==model))throw Error('filter')
  for(const [i,r] of current.entries()){
   const slot=el(i?'angle':'zero')
   if(!slot.innerText.includes(reason[r.reason]))throw Error('end state')
   if(!slot.innerText.includes(r.acks.length+' / '+r.total))throw Error('receipts')
   if(!slot.innerText.includes('已拍 '+r.panels.length+' 站，已签收 '+r.panels.filter(v=>v[2]!==null).length))throw Error('panels')
   n++
   if(model==='fit1')fit+=r.ok
   else if(i===0)left+=r.ok
   else right+=r.ok
  }
  for(const t of [0,splitAt??400,1000,+el('time').max]){
   el('time').value=t;draw()
   for(const id of ['zero','angle']){
    if(/undefined|NaN/.test(el(id).innerHTML)||el(id).querySelectorAll('circle').length!==5)throw Error('pose')
   }
  }
  if(splitAt!==null){el('split').click();if(+el('time').value!==splitAt)throw Error('veto')}
  el('finish').click()
  flow=flow&&document.documentElement.scrollWidth<=innerWidth
 }
}
for(const b of document.querySelectorAll('[data-id]')){b.click();if(b.dataset.id!==el('site').value)throw Error('jump')}
document.body.textContent='tested-'+[n,left,right,fit,flow].join('-')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
             '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=60,check=True).stdout
        if b'tested-148-58-63-4-true' not in html:raise ValueError(html[-240:])
        print(wh,'148 runs, 58 and 63 SR9 completions, 4 fit1 completions including all signed panel checks')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1200,1160','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
