"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('停车对照.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
let n=0,okN=0,sl=0,flow=true
for(let i of [1,2,0]){
 filter(i)
 if(list.length!==[124,5,9][i])throw Error('filter '+i+' count '+list.length)
}
for(const item of list){
 el('site').value=item.id;show()
 for(let k of keys){
  el('row-'+k).querySelector('button').click()
  n++;okN+=item.arms[k].ok
  if(current.id!==item.id||arm!==k||!el('map').querySelector('polyline').points.length||/NaN|undefined/.test(el('map').innerHTML+el('status').innerText))throw Error(item.id)
  flow=flow&&document.documentElement.scrollWidth<=innerWidth
 }
}
for(let row of d.slides){
 el('area').value=row.site;el('test').value=row.injection;el('method').value=row.method;graph();sl++
 if(el('facts').children.length!==4||/NaN|undefined/.test(el('curve').innerHTML+el('facts').innerText)||!el('curve').querySelector('polyline').points.length)throw Error('fault')
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
document.body.textContent='tested-'+[n,okN,sl,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-496-474-32-true' not in html:raise ValueError(html[-260:])
        print(dim,'124 layouts, 496 selections, 32 slides, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
