'use strict';
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const assert=require('node:assert/strict'),{chromium}=require('playwright-core');
const root=path.join(__dirname,'../research');
const fixture=`
 const input=new Float32Array(N*8),payload=new Float32Array(E*4),u32=new Uint32Array(payload.buffer);
 // Set a pre-trace of 1, fire the target, keep the delayed arrival silent.
 input[2]=1;new Uint32Array(input.buffer)[5]=1;
 for(let j=0;j<K;j++){
  input[(j+1)*8+4]=.09;
  u32[j*4]=j+1;u32[j*4+1]=1;
  payload[4*j+2]=j===0?2/3:2*j/K;
  payload[4*j+3]=1;
 }
 upload(input,payload);
 const scratch=buffer(K*8+stride*4,B.MAP_READ|B.COPY_DST);
 async function row(){
  const cmd=dev.createCommandEncoder();
  cmd.copyBufferToBuffer(edges,0,scratch,0,K*8);
  cmd.copyBufferToBuffer(codes,0,scratch,K*8,stride*4);
  q.submit([cmd.finish()]);await scratch.mapAsync(GPUMapMode.READ);
  const bytes=scratch.getMappedRange().slice(0);scratch.unmap();
  const data=new Uint32Array(bytes);let packed=0n;
  for(let i=stride-1;i>=0;i--)packed=(packed<<32n)|BigInt(data[2*K+i]);
  const values=[],widths=[];
  for(let i=0;i<K;i++){
   const width=format===32?32:2<<((data[i*2]>>>21)&3);
   const max=2**width-1;
   values.push(width===32?new Float32Array(bytes)[2*K+i]:Number(packed&BigInt(max))*2/max);
   widths.push(width);packed>>=BigInt(width);
  }
  return {values,widths};
 }
 const before=await row();
 setParams(mainNet,0,false);
 let cmd=dev.createCommandEncoder();dispatch(cmd,'learn');q.submit([cmd.finish()]);
 const frozen=await row();
 setParams(mainNet);
 cmd=dev.createCommandEncoder();
 for(let i=0;i<8;i++)dispatch(cmd,'learn');
 q.submit([cmd.finish()]);
 const learned=await row();
 const stats=await measure();
 window.probe={format,before,frozen,learned,hist:[...stats.slice(887,891)],bytes:codes.size,mask:bits.size};
 dev.destroy();return;
`;
async function test(){
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-webgpu','--use-angle=swiftshader','--enable-features=Vulkan']});
 try{
  const page=await browser.newPage();
  const html=fs.readFileSync(path.join(root,'cube.html'),'utf8');
  const js=fs.readFileSync(path.join(root,'cube.js'),'utf8').split('if(typeof installOrbeGPU')[0];
  await page.goto(pathToFileURL(path.join(root,'cube.js')).href);
  await page.setContent(html.replace('<script src="cube.js"></script>',''));
  await page.addScriptTag({content:js.replace(' upload(c,w);',fixture)});
  for(const bits of [0,4,8,2,32]){
   const r=await page.evaluate(async bits=>{
    document.getElementById('format').value=String(bits);
    await start();return window.probe;
   },bits);
   assert.equal(r.mask,32768);assert.equal(r.hist.reduce((a,b)=>a+b),155648);
   assert.equal(r.bytes,8192*4*Math.ceil(19*(bits||4)/32));
   if(!bits)assert.ok(r.hist.slice(0,3).every(x=>x>0));
   assert.deepEqual(r.frozen.values,r.before.values);
   for(let j=0;j<19;j++){
    const b=r.before.widths[j],tolerance=1/(2**b-1)+.0005;
    const initial=j===0?2/3:2*j/19;
    assert.ok(Math.abs(r.before.values[j]-initial)<=tolerance);
    const expected=Math.min(2,initial+.04*Array.from({length:8},(_,k)=>Math.exp(-.05*(k+2))).reduce((a,b)=>a+b));
    assert.ok(Math.abs(r.learned.values[j]-expected)<=tolerance,'STDP mismatch '+[bits,j,expected,r.learned.values[j]]);
   }
   if(bits===4)assert.ok(r.learned.values[0]>r.before.values[0]);
   console.log(bits||'mixed',r.hist,r.learned.values[0]);
  }
 }finally{await browser.close();}
}
test().catch(err=>{console.error(err);process.exitCode=1;});
