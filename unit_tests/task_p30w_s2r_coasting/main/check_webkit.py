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
code = r'''
(()=>{
 try{
  function assert(v,name){if(!v)throw Error(name)}
  function box(){assert(document.documentElement.scrollWidth<=innerWidth+1,'viewport '+document.documentElement.scrollWidth+' '+m.site+Array.from(document.querySelectorAll('*')).filter(e=>e.scrollWidth>e.clientWidth+1).slice(0,8).map(e=>e.id+' '+e.tagName+' '+e.scrollWidth+' '+e.clientWidth))}
  function scope(key,n){$('filter').value=key;$('filter').onchange();assert(list.length===n,key)}
  function search(v){$('term').value=v;$('term').oninput()}
  assert(m.site==='U801'&&list.length===352,'initial');
  scope('all',352);
  let toggles=0;
  for(const rec of maps){
    $('pick').value=rec.site;$('pick').onchange();
    assert(m===rec&&$('scene').textContent.includes(rec.site),'select '+rec.site);
    assert($('map').getAttribute('aria-label').includes(rec.site),'map');
    box();
    if(m.trial){
      assert($('choices').hidden&&!$('audit').hidden&&$('total').textContent===fmt(rec.routes.buffer.length),'U');
      assert($('results').textContent.includes(rec.dispatch.passed+' / '+rec.dispatch.tests),'U score');
      assert($('decision').textContent.includes(rec.dispatch.tests===7?'突现未通过':'仅空场'),'U outcome');
      assert($('reason').textContent.includes('740 ms'),'U stop');continue;
    }
    if(single(m)){
      assert($('choices').hidden&&!$('audit').hidden&&$('decision').textContent.includes('仅空场'),'T');
      assert($('total').textContent===fmt(rec.routes.buffer.length),'single length');
      assert($('results').textContent.includes(rec.dispatch.passed+' / 3'),'score');
      continue;
    }
    if(!fresh(m)){
      assert($('choices').hidden&&$('segmentsView').hidden&&$('total').textContent==='','old');
      continue;
    }
    assert($('legs').children.length===4&&$('crossing').textContent.includes('7.6'),'route data');
    $('standard').click();
    const snap=toggles===0?$('map').toDataURL():null;
    assert($('total').textContent===fmt(rec.routes.standard.length),'length');
    $('buffer').click();
    assert((!snap||$('map').toDataURL()!==snap)&&mode==='buffer'&&m===rec,'switch '+rec.site);
    assert($('total').textContent===fmt(rec.routes.buffer.length),'length');
    for(const k of [0,1,2,3]){
       $('legs').children[k].click();assert(leg===k,'leg '+k)
    }
    $('all').click();assert(leg===-1,'restore');box();toggles++;
  }
  scope('review',96);scope('u',32);scope('challenge',4);scope('problem',5);scope('double',32);scope('old',256);scope('plain',16);scope('island',16);scope('new',32);
  search('zzznotfound');assert($('content').hidden&&!$('empty').hidden&&$('next').disabled,'empty');
  search('recycling');assert(m.family==='回收分拣','english');
  search('回收分拣');assert(m.family==='回收分拣','chinese');
  search('ｔ-７０１');assert(m.site==='T701'&&list.length===1,'wide');
  search('');$('family').value='回收分拣';$('family').onchange();assert(list.every(r=>r.family==='回收分拣')&&list.length>0,'classification');
  $('reset').click();search('s619');assert(list.length===1&&m.site==='S619','search');
  $('reset').click();$('next').click();assert(m.site==='U802','next');$('prev').click();
  assert(m.site==='U801'&&mode==='buffer','back');
  $('references').parentNode.open=true;box();$('references').parentNode.open=false;
  if(innerWidth<800){show('S617');$('buffer').click()}
  $('pick').focus();assert(document.activeElement===$('pick'),'focus');$('pick').blur();
  window.scrollTo(0,0);
  return JSON.stringify({ok:true, maps:maps.length,toggles,width:innerWidth,height:innerHeight,site:m.site,mode,overflow:document.documentElement.scrollWidth-innerWidth});
 }catch(e){return JSON.stringify({ok:false,why:String(e),stack:e.stack})}
})()
'''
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
    if rec['ok'] and rec['width']==width and rec['toggles']==32:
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
