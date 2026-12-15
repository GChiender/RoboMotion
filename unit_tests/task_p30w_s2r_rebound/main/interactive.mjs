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
assert.ok(html&&out,'node interactive.mjs /abs/制动复核.html /abs/screens')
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
  const results=await page.evaluate(()=>{
   const one=id=>document.getElementById(id), run=(id,i)=>{one(id).selectedIndex=i;one(id).dispatchEvent(new Event('input'))}
   if(document.body.scrollWidth>innerWidth)throw Error('width')
   const counts=['site','arm','room','clip','model','signal'].map(k=>one(k).options.length)
   for(let j=0;j<60;j++){
     run('site',j)
     for(let i=0;i<4;i++){run('arm',i);if(one('compare').rows.length!==4||/NaN/.test(one('note').textContent))throw Error('stop')}
   }
   for(let j=0;j<30;j++){run('room',j);if(one('task').rows.length!==4)throw Error('task')}
   for(let j=0;j<12;j++){
      run('clip',j)
      for(let i=0;i<4;i++){run('model',i);for(let k=0;k<19;k++){run('signal',k);if(!one('error').textContent.includes('采样')||/NaN/.test(one('error').textContent))throw Error('real')}}
   }
   return counts
  })
  assert.deepEqual(results,[60,4,30,12,4,19]);assert.deepEqual(errors,[])
  console.log(width,240,120,912,'ok')
  await page.close()
 }
}finally{await browser.close()}
