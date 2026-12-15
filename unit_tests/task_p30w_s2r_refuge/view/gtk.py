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




 let total=0,jumps=0,denied=0,downgrade=0
 function change(k,v){
   $(k).value=v
   $(k).dispatchEvent(new Event('change'))
 }
 ok(maps.length===32&&all.length===176,'scope')
 ok(status({accepted:1,usable:0})==='复核降级','synthetic downgrade')
 for(let j=0;j<maps.length;j++){
   change('site',j)
   $('pair').click()
   ok(scene===maps[(j+16)%32],'map pair')
   $('pair').click()
   for(const [i,key] of Object.keys(labels).entries()){
      document.querySelectorAll('.trial')[i].click()
      ok(scene===maps[j]&&$('case').value===key,'selection')
      ok(document.querySelectorAll('.trial')[i].getAttribute('aria-pressed')==='true','state')
      ok(document.documentElement.scrollWidth<=innerWidth+1,'wide')
      if(scene.denied.includes(key)){
          ok(!$('blocked').hidden&&$('detail').hidden&&!run,'no route')
          denied++
          continue
      }
      ok(!$('detail').hidden&&$('blocked').hidden&&run===scene.runs[key],'route')
      if(run.accepted&&!run.usable){
        ok($('title').textContent.includes('降级'),'downgrade')
        downgrade++
      }
      ok(document.querySelectorAll('.band').length===6,'timing')
      for(const k of $('jump').children)if(!k.disabled){k.click();jumps++}
      go(0)
      $('next').click()
      ok(index===1,'next')
      $('prev').click()
      ok(index===0,'previous')
      $('seek').value=$('seek').max
      $('seek').dispatchEvent(new Event('input'))
      ok(index===run.sample.length-1&&$('next').disabled,'window')
      total++
   }
 }
 ok(total===176&&denied===80,'incomplete')
 change('site',0)
 change('case','avoid_plus')
 $('play').click()
 ok(timer,'play')
 $('play').click()
 ok(!timer,'stop')
 ok(canvas.getContext('2d').getImageData(550,475,1,1).data[3]>0,'paint')
 window.scrollTo(0,0)
 return JSON.stringify({ok:true,total,jumps,denied,downgrade,dim:innerWidth})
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
