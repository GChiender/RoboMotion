const {chromium}=require(process.env.HOME+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const b=await chromium.launch({executablePath:process.env.HOME+'/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell',args:['--disable-gpu','--disable-background-networking','--renderer-process-limit=1','--no-sandbox']});
 try{
  const p=await b.newPage({viewport:{width:1060,height:1050}});
  await p.context().setOffline(true);
  const err=[];
  p.on('pageerror',e=>err.push(e.message));
  p.on('request',r=>{if(!r.url().startsWith('file:'))err.push(r.url())});
  await p.goto(pathToFileURL(process.argv[2]).href);
  assert.deepEqual(err,[]);
  const results=await p.evaluate(()=>{
   let count=0;
   const select=(id,value)=>{let node=document.getElementById(id);node.value=value;node.dispatchEvent(new Event('change'))};
   for(let e of ['C1','C2','C3','C4','C5','C6','C7','D0','D1','D2'])
   for(let c of ['video0','video2'])
   for(let a of ['0','1','2']){
    select('ev',e);select('cam',c);select('axis',a);
    if(!document.querySelector('#title').textContent.includes(e+' · '+c)||document.querySelectorAll('#grid tr').length!==5||document.querySelectorAll('#error path').length!==(a==='2'?7:6)||document.querySelector('#motion').innerHTML.includes('NaN'))throw Error(e+' '+c+' '+a);
    count++;
   }
   return count;
  });
  assert.equal(results,60);
  const detail=await p.evaluate(()=>{
    let v=document.querySelector('#pos');
    for(let i=0;i<=+v.max;i++){v.value=i;v.dispatchEvent(new Event('input'));let d=document.getElementById('cursor').textContent;if(d.includes('缺测'))return d}
  });
  assert.match(detail,/4902/);
  await p.selectOption('#ev','C3');
  await p.locator('#motion').click({position:{x:200,y:75}});
  assert.notEqual(await p.locator('#pos').inputValue(),'0');
  assert.match(await p.locator('#grid').textContent(),/-5 ~ 18/);
  await p.setViewportSize({width:360,height:820});
  await p.evaluate(()=>window.dispatchEvent(new Event('resize')));
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),360);
  assert.deepEqual(err,[]);
  console.log('OK',results,detail,await p.locator('#rating').textContent(),'mobile 360 px, unknown resources 0');
 }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
