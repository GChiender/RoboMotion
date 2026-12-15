"""Offline WebKitGTK interaction and viewport checks. Run with /usr/bin/python3."""
from pathlib import Path
import hashlib
import sys
import json
import gi

gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib

file = Path(sys.argv[1])
page = file.read_text()
width = int(sys.argv[2])
if any(token in page.lower() for token in ('http:','https:','fetch(','websocket','<iframe')):
    raise ValueError('external resource')
win = Gtk.OffscreenWindow()
win.set_default_size(width,1240 if width<800 else 1080)
view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
win.add(view)
code = r"""
(()=>{
 try{
  function ok(b,n){if(!b)throw Error(n)}
  function box(){ok(document.documentElement.scrollWidth<=innerWidth+1,'width '+m.id+' '+document.documentElement.scrollWidth)}
  let n=0,failed=0,handover=0;
  ok(totals.join()==='27,30,30','totals');
  for(const rec of maps){
   $('mapId').value=rec.id;$('mapId').onchange();box();
   ok(m===rec&&$('step').options.length===m.tasks.length,'identity');
   $('peak').click();ok(j===largest(),'peak');
   for(let k=0;k<3;k++){
     const r=m.cases[k];
     $('highlight').value=k;$('highlight').onchange();
     ok($('stats').children[k].textContent.includes(fix(r.length_m)+' m'),'meters');
     ok($('stats').children[k].textContent.includes(sec(r.end_ms)),'clock');
     $('step').value=r.steps.length-1;$('step').onchange();box();
     if(!r.chosen){
       failed++;ok($('stats').children[k].textContent.includes('未到家点'),'dock '+m.id);
       ok($('breakdown').children[k].textContent.includes('余转触发复核'),'fail');
       if(curves[k]?.inherited){
         handover++;
         ok($('breakdown').children[k].textContent.includes('延续'),'inherited')
       }
     }
     $('home').click();
     ok(j===m.tasks.length-1,'home');
     if(!r.chosen)ok(!curves[k],'no fake arrival');
     n++;
   }
   if(firstIssue()>=0){$('issue').click();ok(j===firstIssue(),'first')}
   $('seek').value=0;$('seek').oninput();
   if(max){$('after').click();ok(+$('seek').value===1,'step');$('before').click();ok(+$('seek').value===0,'prev')}
   $('foot').parentNode.open=true;box();$('foot').parentNode.open=false;
  }
  for(const key of ['diff','fail','pass','all']){
    $('filter').value=key;$('filter').onchange();ok(list.length>0,'filter '+key);
  }
  $('reset').click();$('next').click();ok(m.id==='T702','comparison');
  if(innerWidth<800)$('step').value=27;else $('step').value=26;
  $('step').onchange();box();
  window.scrollTo(0,0);
  return JSON.stringify({ok:true,width:innerWidth,height:innerHeight,checked:n,failed,handover,site:m.id,step:j+1,overflow:document.documentElement.scrollWidth-innerWidth})
 }catch(e){return JSON.stringify({ok:false,why:String(e),stack:e.stack})}
})()
"""
passed = False


def capture():
    global passed
    win.get_pixbuf().savev(sys.argv[3],'png',[],[])
    passed = True
    Gtk.main_quit()
    return False


def done(obj, result, data):
    js = obj.evaluate_javascript_finish(result).to_string()
    print(hashlib.sha256(page.encode()).hexdigest(),js,flush=True)
    rec = json.loads(js)
    if rec['ok'] and rec['width']==width and rec['checked']==96 and rec['failed']==9:
        GLib.timeout_add(300,capture)
    else:
        Gtk.main_quit()


def loaded(obj, event):
    if event==WebKit2.LoadEvent.FINISHED:
        obj.evaluate_javascript(code,-1,None,None,None,done,None)


view.connect('load-changed',loaded)
win.show_all()
GLib.timeout_add_seconds(60,Gtk.main_quit)
view.load_html(page,None)
Gtk.main()
sys.exit(0 if passed else 1)
