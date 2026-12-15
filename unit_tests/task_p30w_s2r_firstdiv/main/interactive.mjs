/** Verify local interaction and every geometric case without network or GPU. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {mkdirSync} from 'node:fs'
import {resolve,join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
 paths:[fileURLToPath(new URL('../../../Tools/robodog_lab/web',import.meta.url)),
        home+'/Workspace/RoboDog/Tools/robodog_lab/web',
        home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html&&out,'node interactive.mjs /abs/首帧与冗余.html /abs/screens')
mkdirSync(out,{recursive:true})
const href=pathToFileURL(resolve(html)).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--disable-extensions']
})
try{
 for(const width of [1280,390]){
  const page=await browser.newPage({offline:true,viewport:{width,height:980}})
  let errors=[];page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.url()!==href)errors.push(r.url())})
  await page.goto(href)
  await page.screenshot({path:join(out,width+'.png'),fullPage:true})
  const count=await page.evaluate(()=>{
    const one=id=>document.getElementById(id)
    function pick(id,n){let a=one(id);a.selectedIndex=n;a.dispatchEvent(new Event('change'))}
    function verify(id){let el=one(id);if(!el.innerHTML||/undefined|NaN|Infinity/.test(el.innerHTML)||document.body.scrollWidth>innerWidth)throw Error(id+' with '+one('site').value+' '+one('kind').value)}
    let a=0,b=0,c=0
    for(let i=0;i<one('site').length;i++)for(let j=0;j<one('kind').length;j++){
      pick('site',i);pick('kind',j);verify('job');a++
      if(one('job').textContent.includes('三个站点')!==[0,2].includes(j))throw Error('receipt')
    }
    for(let i=0;i<4;i++){
      pick('pulse',i)
      if(one('which').selectedIndex!==i)throw Error('sync')
      for(let j=0;j<4;j++){pick('horizon',j);verify('body');c++}
      for(let j=0;j<3;j++){
        pick('axis',j)
        for(let n=0;n<24;n++){
          one('step').value=n;one('step').dispatchEvent(new Event('input'))
          verify('curve');verify('swap');verify('cursor');b++
        }
      }
    }
    for(let i=0;i<9;i++){pick('clip',i);verify('coverage');verify('strip')}
    return [a,b,c,one('clip').length]
  })
  assert.deepEqual(count,[272,288,16,9])
  assert.deepEqual(errors,[])
  console.log(width,...count)
  await page.close()
 }
}finally{await browser.close()}
