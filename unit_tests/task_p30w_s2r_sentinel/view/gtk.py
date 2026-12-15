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



 let total=0,jumps=0
 function change(k,v){
   $(k).value=v
   $(k).dispatchEvent(new Event('change'))
 }
 for(const opt of $('site').options){
   change('site',opt.value)
   if(opt.value==='N417'){ok($('grid').hidden&&!$('blocked').hidden,'no route');continue}
   ok(!$('grid').hidden&&$('blocked').hidden,'route')
   for(const side of ['minus','plus','clear']){
      change('side',side)
      let i=0
      for(const b of document.querySelectorAll('.trial')){
         b.click()
         ok(active===cases[i++]&&active.site===opt.value&&active.side===side,'selection')
         ok(b.getAttribute('aria-pressed')==='true','state')
         ok(document.querySelectorAll('canvas').length===1,'curve')
         for(const j of $('jump').children)if(!j.disabled){j.click();jumps++}
         $('seek').value=$('seek').max
         $('seek').dispatchEvent(new Event('input'))
         ok($('readout').textContent.includes($('seek').max),'scrub')
         ok($('events').children.length===active.events.length,'events')
         ok(document.documentElement.scrollWidth<=innerWidth+1,'wide')
         total++
      }
   }
 }
 ok(total===152,'incomplete')
 change('site','N411')
 change('side','minus')
 ok(active.lead_ms===1500&&active.reserve_ms===38,'reference')
 window.scrollTo(0,0);return JSON.stringify({ok:true,total,jumps,dim:innerWidth})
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
