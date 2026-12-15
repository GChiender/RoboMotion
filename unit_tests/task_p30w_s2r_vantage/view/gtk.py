"""WebKitGTK ephemeral offline rendering and interaction tests."""
import json,sys,gi,hashlib
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib

folder=Path(sys.argv[1]);width=int(sys.argv[2])
page=folder.read_text()
assert page==folder.read_text() and 'http:' not in page and 'https:' not in page and len(page.encode())<12_000_000
print(len(page.encode()),hashlib.sha256(page.encode()).hexdigest(),flush=True)
win=Gtk.OffscreenWindow()
win.set_default_size(width,1170)
view=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral());win.add(view)
code=r"""
(()=>{
 try{
 function ok(v,k){if(!v)throw Error(k)}


 ok(pair.site==='N411'&&pair.kind==='matched','default');
 let n=0,jumps=0,samples=0,swaps=0,clicks=0;
 for(const p of pairs){
  $('site').value=p.site;$('kind').value=p.kind;$('kind').dispatchEvent(new Event('change'));
  ok(p===pair,'selection');
  for(const j of $('jumps').children){if(!j.disabled)clicks++;j.click();jumps++}
  ok(document.querySelectorAll('svg').length===2&&document.querySelectorAll('.bar').length===5,'surface');
  for(let i of [0,2,1,3]){
   $('left').value=i%2?0:1;$('left').dispatchEvent(new Event('change'));
   $('right').value=i;$('right').dispatchEvent(new Event('change'));
   ok(chosen[1]===i,'select candidate');
   for(let k=0;k<4;k++)if(k!==i){
    ok(!$('left').options[k].disabled&&$('left').options[i].disabled,'exclusive');
    $('left').value=k;$('left').dispatchEvent(new Event('change'));
    ok(chosen[0]===k&&chosen[1]===i&&$('right').options[k].disabled,'swap');
    swaps++;
   }
   const r=p.arms[i];
   go(r.closest);ok($('circle1').style.display!=='none','circle');
   ok(Math.abs(Math.min(...z[i].gap)-r.minimum)<=.00501,'min gap');
   let center=1e6;
   for(let k=0;k<5760;k++){
    const at=p.active[Math.floor(k/2880)][0]+k%2880;
    let [x,y,h]=z[i].pose.map(a=>a[at]),dx=target[0][k]-x,dy=target[1][k]-y;
    let u=Math.abs(dx*Math.cos(h)+dy*Math.sin(h))-.497,v=Math.abs(dy*Math.cos(h)-dx*Math.sin(h))-.308;
    center=Math.min(center,Math.hypot(dx,dy)*1000);let mm=(Math.hypot(Math.max(u,0),Math.max(v,0))+Math.min(Math.max(u,v),0)-.14)*1e3;
    ok(Math.abs(mm-z[i].gap[k])<.035,'body geometry');samples++;
   }
   ok(Math.abs(center-r.minCenter)<.02,'center');
   $('zone').click();ok($('zone1').style.display==='none','hide zone');$('zone').click();
   $('full').click();ok($('full').checked,'map');$('full').click();
  }
  $('slider').value=8;$('slider').dispatchEvent(new Event("input"));
  $('next').click();ok(idx===9,'next');$('prev').click();ok(idx===8,'prev');
  go(28000);ok($('circle0').style.display==='none','off');
  n++
 }
 for(let k of ['worst','edge','safe','reset'])$(k).click();
 $('play').click();ok(timer,'playing');$('play').click();ok(!timer,'pause');
 ok(n===21&&swaps===252&&document.documentElement.scrollWidth<=innerWidth+1,'counts/overflow');
 return JSON.stringify({ok:true,n,jumps,clicks,samples,swaps,summary:$('counter').textContent,dim:innerWidth});
 }catch(e){return JSON.stringify({ok:false,message:String(e),stack:e.stack})}
})()"""
passed=False
def capture():
    win.get_pixbuf().savev(sys.argv[3],'png',[],[])
    Gtk.main_quit()
    return False
def done(obj,res,data):
    global passed
    js=obj.evaluate_javascript_finish(res).to_string()
    print(js,flush=True)
    passed=json.loads(js)['ok']
    if passed:GLib.timeout_add(300,capture)
    else:Gtk.main_quit()
def loaded(obj,event):
    if event==WebKit2.LoadEvent.FINISHED:obj.evaluate_javascript(code,-1,None,None,None,done,None)
view.connect('load-changed',loaded)
win.show_all()
GLib.timeout_add_seconds(60,Gtk.main_quit)
view.load_html(page,None)
Gtk.main()
sys.exit(0 if passed else 1)
