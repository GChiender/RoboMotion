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
  function box(){ok(document.documentElement.scrollWidth<=innerWidth+1,'overflow '+r.site+' '+r.kind+' '+document.documentElement.scrollWidth+' '+Array.from(document.querySelectorAll('*')).filter(el=>el.getBoundingClientRect().right>innerWidth+1).map(el=>[el.tagName,el.id,el.getBoundingClientRect().right]).join('|'))}
  function scope(k,n){$('filter').value=k;$('filter').onchange();ok(list.length===n,k+' count '+list.length)}
  ok(maps.length===32&&allRuns.length===256,'inventory');
  let checked=0,failed=0,entered=0,visits=0;
  for(const scene of maps){
   $('site').value=scene.id;$('site').onchange();
   ok($('trial').options.length===8,'trials');
   for(const run of scene.trials){
    $('trial').value=allRuns.indexOf(run);$('trial').onchange();
    ok(r===run&&r.site===scene.id,'identity');
    ok(points[0][0]===0&&points[points.length-1][0]===r.end_ms,'time');
    ok(Math.abs(points[points.length-1][4]-r.length_m)<.00051,'length');
    ok($('duration').textContent===sec(r.end_ms),'duration');
    ok($('meters').textContent===fix(r.length_m)+' m','meters');
    ok($('status').textContent===(r.chosen?'离线通过':'需要复核'),'status');
    box();
    if(!r.chosen){
     failed++;$('highlight').click();
     ok(points[index][0]>=marker(r),'event');
     if(r.overlap_ms){entered++;ok(closeup,'zoom');ok(pre[3*index+2]&1,'person '+r.site)}
    }
    if(r.return_ms!=null){
     $('visits').children[3].click();ok(points[index][0]===r.return_ms,'return');
    }
    visits+=r.signed;
    $('end').click();ok(points[index][0]===r.end_ms,'end');box();
    checked++;
   }
  }
  scope('failed',72);scope('dock',10);scope('pass',184);scope('overlap',64);
  $('reset').click();$('next').click();ok(r.plan==='buffer','buffer');$('prev').click();ok(r.plan==='standard','original');
  $('trial').value=6;$('trial').onchange();$('begin').click();$('forward').click();ok(points[index][0]===20,'step');
  $('play').click();ok(frame>0,'play');$('play').click();ok(frame===0,'pause');
  $('back').click();ok(index===0,'back');
  $('early').click();ok(closeup,'close');$('highlight').click();box();
  if(innerWidth<800){$('reset').click();scope('dock',10);$('highlight').click()}
  window.scrollTo(0,0);
  return JSON.stringify({ok:true,width:innerWidth,height:innerHeight,site:r.site,kind:r.kind,checked,entered,failed,visits,overflow:document.documentElement.scrollWidth-innerWidth});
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
    if rec['ok'] and rec['width']==width and rec['checked']==256:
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
