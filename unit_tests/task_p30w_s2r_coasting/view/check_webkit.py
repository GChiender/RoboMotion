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
  function ok(v,k){if(!v)throw Error(k)}
  function box(){ok(document.documentElement.scrollWidth<=innerWidth,'overflow '+scene.site)}
  let n=0,failed=0,switched=0;
  for(const item of scenes){
    $(item.site).click();box();
    ok(scene===item&&$('modes').rows.length===7,'scene');
    for(let i=1;i<7;i++){
      $('modes').rows[i].querySelector('button').click();
      ok($('summary').textContent.includes(fix(trial.spin)),'spin');
      ok(trial===item.runs[i]&&$('summary').textContent.includes(outcome(trial)),'candidate');
      n++;failed+=!trial.passed;
      $('range').selectedIndex=0;$('range').onchange();
      for(let k=0;k<4;k++){
        $('axis').selectedIndex=k;$('axis').onchange();
        $('prior').click();ok(time===-20,'-20');$('zero').click();ok(time===0,'zero');
        ok($('values').rows[0].cells[2].textContent===fix(trial.samples[10][4+k]),'hip '+k);
        $('early').click();ok(time===120,'120');
        ok($('values').rows[2].cells[1].textContent===fix(base.samples[16][2]),'omega');
        ok($('chart').getAttribute('aria-label').includes(item.site),'chart');
        switched++;box()
      }
      $('range').selectedIndex=1;$('range').onchange();
      $('seek').value=$('seek').max;$('seek').oninput();
      ok($('next').disabled&&time===Math.max(trial.until,base.until)-20,'limits');
      $('back').click();ok(!$('next').disabled,'back');
      $('sources').parentElement.open=true;box();$('sources').parentElement.open=false;
    }
  }
  $('reset').click();ok(trial.mode==='long'&&scene.site==='T702'&&time===120&&axis===1,'default');
  ok($('chart').toDataURL().length>5000,'canvas');
  if(innerWidth<700)$('S604').click();
  window.scrollTo(0,0);
  return JSON.stringify({ok:true,width:innerWidth,height:innerHeight,checked:n,failed,switched,site:scene.site,overflow:document.documentElement.scrollWidth-innerWidth})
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
    if rec['ok'] and rec['width']==width and rec['checked']==18 and rec['failed']==16 and rec['switched']==72:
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
