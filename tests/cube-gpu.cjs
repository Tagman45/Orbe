const {chromium}=require('playwright-core');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const root=path.join(__dirname,'../research');
async function check(){
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-webgpu','--use-angle=swiftshader','--enable-features=Vulkan']});
 try{
  const page=await browser.newPage();
  page.on('pageerror',e=>console.error(e));page.on('console',m=>console.log(m.text()));
  const script=fs.readFileSync(path.join(root,'cube.js'),'utf8');
  const probe=`
   const fake=new Float32Array(w.length),idx=new Uint32Array(fake.buffer);
   const excit=new Float32Array(c.length);
   for(let i=0;i<12;i++){
    excit[i*8+4]=.09;
    for(let j=0;j<i;j++){idx[(i*K+j)*4]=j;fake[(i*K+j)*4+2]=2;}
   }
   upload(excit,fake);
   const full=await measure();
   fake[(11*K+2)*4+2]=0;upload(excit,fake);
   const broken=await measure();
   const checkWeights=buffer(codes.size,B.COPY_DST|B.MAP_READ);
   const testCmd=dev.createCommandEncoder();dispatch(testCmd,'regulate');
   testCmd.copyBufferToBuffer(codes,0,checkWeights,0,codes.size);q.submit([testCmd.finish()]);
   await checkWeights.mapAsync(GPUMapMode.READ);
   const values=new Float32Array(checkWeights.getMappedRange());
   let error=0;
   for(let i=0;i<N;i++){
    let sum=0;
    for(let k=0;k<K;k++)sum+=values[i*K+k];
    error=Math.max(error,Math.abs(sum-K));
   }
   window.errorSum=error;
   window.proof=[...full.slice(1,12),broken[11],...full.slice(13,25)];
  `;
  const html=fs.readFileSync(path.join(root,'cube.html'),'utf8');
  await page.goto(pathToFileURL(path.join(root,'cube.js')).href);
  await page.setContent(html.replace('<script src="cube.js"></script>',''));
  await page.addScriptTag({content:'{'+script.replace("const format=Number(bridge?bridge.format:el('format').value);","const format=32;").replace(' upload(c,w);',probe+' upload(c,w);')+'}'});
  await page.waitForFunction(()=>window.proof);
  assert.deepEqual(await page.evaluate(()=>window.proof),[66,220,495,792,924,792,495,220,66,12,1,0,0,1,2,3,4,5,6,7,8,9,10,11]);
  const error=await page.evaluate(()=>window.errorSum);
  assert.ok(error<1e-5);console.log('GPU simplex fixtures passed',error);
 }finally{await browser.close();}
}
check().catch(e=>{console.error(e);process.exitCode=1;});
