'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const http=require('node:http');
const path=require('node:path');
const playwright=require('playwright');
const engine=process.env.GENESIS_BROWSER||'chromium';
assert(['chromium','webkit'].includes(engine));
const server=http.createServer(async(req,res)=>{
  const name=new URL(req.url,'http://localhost').pathname;
  if(name!=='/'&&name!=='/index.html'){res.writeHead(404);res.end();return;}
  try{
    const html=await fs.readFile(path.join(__dirname,'../index.html'));
    res.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});res.end(html);
  }catch(e){res.writeHead(500);res.end(String(e));}
});
(async()=>{
  let browser;
  try{
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    const base='http://127.0.0.1:'+server.address().port;
    browser=await playwright[engine].launch({headless:true});
    await fs.mkdir('test-results/genesis',{recursive:true});
    for(const [name,viewport] of [['desktop',{width:1280,height:800}],['mobile',{width:393,height:852}]]){
      const context=await browser.newContext({viewport,deviceScaleFactor:1,isMobile:name==='mobile',hasTouch:name==='mobile'});
      const errors=[],external=[];
      await context.route('**/*',route=>{
        if(new URL(route.request().url()).origin===base)return route.continue();
        external.push(route.request().url());return route.abort();
      });
      await context.addInitScript(()=>Object.defineProperty(navigator,'gpu',{value:undefined,configurable:true}));
      const page=await context.newPage();page.on('pageerror',err=>errors.push(String(err)));
      const by=id=>page.locator('#'+id);
      await page.goto(base);
      await page.waitForFunction(()=>typeof readOrbeFaceSnapshot==='function'&&readOrbeFaceSnapshot()!==null);
      const canvas=await by('cv').boundingBox();
      assert(canvas&&canvas.width>250&&canvas.height>250,'visible canvas');
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'no horizontal overflow');
      assert.equal(await by('orbe-drawer').isVisible(),false);
      const measured=await page.evaluate(()=>({faces:readOrbeGeometrySnapshot().faces.length,rates:readOrbeFaceSnapshot().rates,nodes:readOrbeInternalSnapshot().nodes?.length}));
      assert.equal(measured.faces,11);assert.equal(measured.rates.length,11);
      assert(measured.rates.every(x=>Number.isFinite(x)&&x>=0&&x<=1));
      await by('orbe-functions').click();
      await by('zoom-in').click();assert.equal(await by('zoom-value').textContent(),'125 %');
      await by('zoom-reset').click();assert.equal(await by('zoom-value').textContent(),'100 %');
      await by('drawer-close').click();
      await by('question').fill('Pourquoi une étoile brille ?');
      await by('question-form').locator('button').click();
      assert.match(await by('question-result').textContent(),/Zones les plus actives/);
      assert.equal(await page.evaluate(()=>readOrbeFaceSnapshot().source),'replay');
      await by('back-live').click();
      await page.screenshot({path:'test-results/genesis/stable-'+name+'.png',fullPage:true});
      assert.deepEqual(errors,[],'no page error');assert.deepEqual(external,[],'no external request');
      console.log(JSON.stringify({browser:engine,view:name,canvas,faces:measured.faces,pageErrors:errors,externalRequests:external}));
      await context.close();
    }
  }finally{if(browser)await browser.close();await new Promise(resolve=>server.close(resolve));}
})().catch(err=>{console.error(err);process.exitCode=1;});
