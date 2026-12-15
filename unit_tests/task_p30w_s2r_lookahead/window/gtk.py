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
 let samples=0,pages=0,misses=0
 function width(){ok(document.documentElement.scrollWidth<=innerWidth+1,'width '+innerWidth)}
 for(let j=0;j<10;j++){
   $('stops').children[j].click()
   ok(w===windows[j]&&w.data.length===w.pairs,'choice')
   ok($('trace').getContext('2d').getImageData(5,20,1,1).data[3]>0,'paint')
   $('slider').value=0;$('slider').dispatchEvent(new Event('input'))
   ok(i===0&&$('prev').disabled,'first')
   $('next').click();ok(i===1,'next');$('prev').click();ok(i===0,'prev')
   $('slider').value=$('slider').max;$('slider').dispatchEvent(new Event('input'))
   ok(i===w.pairs-1&&$('next').disabled,'last')
   if(w.pos>=0){$('jump').click();ok(i===w.pos&&(w.data[i][6]&128),'jump')}
   if(!$('warn').disabled){$('warn').click();ok(w.data[i][6]&12,'warn')}
   samples+=w.pairs;width()
 }
 ok(samples===4753,'samples')
 for(let j=0;j<9;j++){
   $('modes').children[j].click()
   ok(mode===j,'mode')
   for(let k=0;k<48;k++){
     $('matrix').children[k].click()
     ok(key===nums[k]&&$('cams').children.length===2,'pair')
     let bad=stats[modes[j]].miss.includes(key)
     ok(bad===$('pairState').innerText.includes('双侧均静默'),'miss')
     if(bad)misses++
     pages++;width()
   }
   if(!$('example').disabled){$('example').click();ok(stats[modes[j]].miss.includes(key),'example')}
 }
 $('a').click();ok(mode===2&&key===681&&$('cams').innerText.includes('294'),'681')
 $('example').click();ok(key===1276&&$('cams').innerText.includes('299'),'1276')
 $('base').click();ok(mode===1&&$('base').disabled&&key===1276,'base')
 $('b').click();ok(key===1276&&mode===2,'b')
 ok(pages===432&&misses===11,'coverage')
 $('a').click()
 for(const d of document.querySelectorAll('details')){d.open=true;width();d.open=false}
 $('stops').children[9].click()
 if (showFault){document.getElementById("blur").scrollIntoView()} else {window.scrollTo(0,0)}
 return JSON.stringify({ok:true,pages,samples,misses,width:innerWidth})
 }catch(e){return JSON.stringify({ok:false,message:String(e),stack:e.stack})}
})()"""
code=code.replace("showFault","true" if len(sys.argv)>4 else "false")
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
GLib.timeout_add_seconds(120,Gtk.main_quit)
view.load_html(page,None)
Gtk.main()
sys.exit(0 if passed else 1)
