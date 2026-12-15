"""Verify the self-contained local report in Chromium, including each route interaction."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('巡检轨迹.html')
test="""

let checked=0;
for(const id of ids) {
 site.value=id
 for(const m of ['sr9','fit1']){
  model.value=m;model.onchange()
  if(!$('map').querySelector('polyline')||pick.max!=data[id][m].steps.length)throw Error('coverage')
  for(let i=1;i<=+pick.max;i++) {
   pick.value=i;pick.oninput()
   const msg=$('bars').innerText
   if(msg.includes('undefined')||msg.includes('NaN')||!$('pass').innerText.includes('通过')||
       $('bars').querySelectorAll('.row').length!==4)throw Error('step')
   checked++
  }
  $('advance').click()
  if(pick.value!='1')throw Error('wrapping')
  $('worst').click()
  if(data[id][m].steps[+pick.value-1].mm!==Math.max(...data[id][m].steps.map(q=>q.mm)))throw Error('worst')
 }
}
$('next').click()
if(site.selectedIndex!==0)throw Error('next site')
$('edge').click()
if(!$('pass').innerText.includes('超线')||!$('pass').innerText.includes('0.05014'))throw Error('P38 warning')
document.body.textContent='all-maps-verified-'+checked+'-layout-'+(document.documentElement.scrollWidth<=innerWidth?'ok':'overflow')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
        '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=80,check=True).stdout
        if b'all-maps-verified-2696-layout-ok' not in html:
            raise ValueError(html[-180:])
        print(wh,'60 maps, 2696 actions OK')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1230,1100','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=30,check=True)
