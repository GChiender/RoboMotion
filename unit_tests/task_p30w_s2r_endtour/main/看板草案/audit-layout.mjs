import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
const require=createRequire(import.meta.url),home=process.env.HOME;
const {chromium}=require(require.resolve('playwright-core',{paths:[home+'/Workspace/RoboDog/Tools/robodog_lab/web',home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']}));
const browser=await chromium.launch({executablePath:home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage']});
try{
 for(const width of [320,390,768,820,1024,1280,1440]){
   const page=await browser.newPage({offline:true,viewport:{width,height:940}})
   await page.goto(pathToFileURL(resolve('占位样本_不作实测.html')).href)
   await page.locator('#arms [data-arm=cut]').click()
   const state=await page.evaluate(()=>Object.fromEntries(['body','#summary','#selected','#sites','#motion','#shafts'].map(q=>{
     const x=document.querySelector(q);return [q,x.scrollWidth-x.clientWidth]})))
   console.log(width,state)
   if(width===390||width===1280){
    await page.locator('#motion').screenshot({path:'布局预览/运动'+width+'.png'})
    await page.locator('#selected').screenshot({path:'布局预览/断图'+width+'.png'})
   }
   await page.close();
 }
}finally{await browser.close()}
