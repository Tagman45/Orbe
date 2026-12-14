'use strict';
const el=id=>document.getElementById(id);
function fail(e){el('status').textContent=String(e.message||e);el('run').disabled=true;console.error(e);}
async function start(bridge){
 const adapter=await navigator.gpu?.requestAdapter();
 if(!adapter)throw Error('WebGPU indisponible. Utiliser un navigateur compatible en contexte sécurisé.');
 const dev=await adapter.requestDevice(),q=dev.queue,B=GPUBufferUsage;
 const problem=bridge?bridge.fail:fail;
 dev.onuncapturederror=e=>problem(e.error);
 dev.lost.then(info=>{if(info.reason!=='destroyed')problem(info.message||'GPU déconnecté');});
 const N=8192,K=19,E=N*K;
 const format=Number(bridge?bridge.format:el('format').value);
 if(![0,2,4,8,32].includes(format))throw Error('Précision inconnue');
 const stride=Math.ceil((format||4)*K/32);
 const buffer=(size,usage=B.STORAGE|B.COPY_DST|B.COPY_SRC)=>dev.createBuffer({size,usage});
 const read=buffer(892*4,B.COPY_DST|B.MAP_READ);
 const shader=dev.createShaderModule({code:bridge?.shader??el('gpu').textContent});
 const errors=(await shader.getCompilationInfo()).messages.filter(m=>m.type==='error');
 if(errors.length){dev.destroy();throw Error(errors.map(m=>m.lineNum+' '+m.message).join('\n'));}
 const layout=dev.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:binding===5?'uniform':'storage'}}))});
 const pipeline=dev.createPipelineLayout({bindGroupLayouts:[layout]});
 const stages={};
 for(const entryPoint of ['integrate','learn','regulate','reprofile','filterGraph','countFlags'])
  stages[entryPoint]=await dev.createComputePipelineAsync({layout:pipeline,compute:{module:shader,entryPoint}});
 function allocate(population){
  const cells=buffer(N*32),edges=buffer(E*8),ring=buffer(N*16*4),bits=buffer(N*4);
  const report=buffer(read.size),params=buffer(32,B.UNIFORM|B.COPY_DST),codes=buffer(N*stride*4);
  const bindings=[cells,edges,ring,bits,report,params,codes];
  const group=dev.createBindGroup({layout,entries:bindings.map((buffer,binding)=>({binding,resource:{buffer}}))});
  return {population,cells,edges,ring,bits,report,params,codes,group,
   bytes:bindings.reduce((s,b)=>s+b.size,0),release(){for(const b of bindings)b.destroy();}};
 }
 let mainNet=allocate(bridge?.population||N),trial=null;
 const {cells,edges,ring,bits,report,codes}=mainNet;
 const params=bridge?null:buffer(32,B.UNIFORM|B.COPY_DST);
 let tick=0,yaw=.65,pitch=.4,running=false,busy=false,render=()=>{};
 function fork(population){
  if(trial||population>=N+1||population<1||!Number.isInteger(population)||population===mainNet.population)return;
  trial=allocate(population);
  const cmd=dev.createCommandEncoder();
  for(const name of ['cells','edges','ring','codes','report']){
   cmd.copyBufferToBuffer(mainNet[name],0,trial[name],0,mainNet[name].size);
  }
  q.submit([cmd.finish()]);
 }
 if(!bridge){
 const canvas=el('view'),ctx=canvas.getContext('webgpu'),format=navigator.gpu.getPreferredCanvasFormat();
 ctx.configure({device:dev,format});
 const draw=dev.createShaderModule({code:`
 struct P{tick:u32,drive:u32,yaw:f32,pitch:f32,aspect:f32}
 @group(0) @binding(0) var<storage,read> cells:array<f32>;
 @group(0) @binding(1) var<storage,read> stats:array<u32>;
 @group(0) @binding(2) var<uniform> p:P;
 struct V{@builtin(position) pos:vec4f,@location(0) color:vec4f}
 @vertex fn vertex(@builtin(vertex_index) v:u32,@builtin(instance_index) i:u32)->V{
  var j=i;var line=v>=6u;
  if(line){
   if(stats[12]==0u||i>=66u){return V(vec4f(2.,2.,0.,1.),vec4f(0.));}
   var a=0u;var b=i;
   loop{if(b<11u-a){break;}b-=11u-a;a++;}
   j=stats[13u+select(a,b+a+1u,v==7u)];
  }
  let g=vec3f(f32(j%32u)/31.,f32(j/32u%16u)/15.,f32(j/512u)/15.)-.5;
  let x=g.x*cos(p.yaw)-g.z*sin(p.yaw);
  let z=g.x*sin(p.yaw)+g.z*cos(p.yaw);
  let xy=vec2f(x,g.y*cos(p.pitch)-z*sin(p.pitch));
  let aspect=vec2f(min(1.,p.aspect),min(1.,1./p.aspect));
  let t=min(1.,cells[j*8u+2u]);
  var col=select(vec3f(1.,.4,.12),vec3f(.1,.94,1.),cells[j*8u+4u]>0.);
  var pos=xy*1.12;
  if(line){return V(vec4f(pos*aspect,0.,1.),vec4f(1.,.8,.2,.9));}
  let corners=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1));
  pos+=corners[v]*(.0028+.005*t);
  return V(vec4f(pos*aspect,0.,1.),vec4f(col,.14+.86*t));
 }
 @fragment fn fragment(in:V)->@location(0) vec4f{return in.color;}`});
 const pipelines=[];
 for(const topology of ['triangle-list','line-list']){
  const pipe=await dev.createRenderPipelineAsync({layout:'auto',vertex:{module:draw,entryPoint:'vertex'},fragment:{module:draw,entryPoint:'fragment',targets:[{format,blend:{color:{srcFactor:'src-alpha',dstFactor:'one'},alpha:{}}}]},primitive:{topology}});
  const bind=dev.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[cells,report,params].map((buffer,binding)=>({binding,resource:{buffer}}))});
  pipelines.push({pipe,bind});
 }
 render=function(){
  canvas.width=canvas.clientWidth;canvas.height=canvas.clientHeight;
  q.writeBuffer(params,8,new Float32Array([yaw,pitch,canvas.height/canvas.width]));
  const cmd=dev.createCommandEncoder(),pass=cmd.beginRenderPass({colorAttachments:[{view:ctx.getCurrentTexture().createView(),loadOp:'clear',clearValue:[.008,.025,.055,1],storeOp:'store'}]});
  pipelines.forEach(({pipe,bind},i)=>{pass.setPipeline(pipe);pass.setBindGroup(0,bind);pass.draw(i?2:6,i?66:N,i?6:0);});
  pass.end();q.submit([cmd.finish()]);
 }
 canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
 canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){yaw+=e.movementX*.01;pitch+=e.movementY*.01;render();}};
 window.onresize=render;
 }
 function setParams(net,drive=0,plastic=true){
  q.writeBuffer(net.params,0,new Uint32Array([tick,drive,net.population,format,stride,+plastic]));
 }
 function dispatch(cmd,name,net=mainNet){
  const pass=cmd.beginComputePass();pass.setPipeline(stages[name]);pass.setBindGroup(0,net.group);
  pass.dispatchWorkgroups(N/64);pass.end();
 }
 async function measure(net=mainNet){
  const cmd=dev.createCommandEncoder();
  cmd.clearBuffer(net.report,0,100);cmd.clearBuffer(net.report,108);
  dispatch(cmd,'filterGraph',net);dispatch(cmd,'countFlags',net);
  cmd.copyBufferToBuffer(net.report,0,read,0,read.size);q.submit([cmd.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const a=new Uint32Array(read.getMappedRange().slice(0));read.unmap();
  if(!bridge){
   el('result').textContent=tick+' ms · '+a[26]+' impulsions · '+a[25]+' recâblages · '+a[11]+' simplexes de dimension 11';
   el('counts').textContent=Array.from(a.slice(0,12),(v,i)=>'D'+i+'  '+v).join('   ')+(a[12]?'\n'+a.slice(13,25).join(' → '):'');
  }
  return a;
 }
 async function publish(){
  const a=await measure();
  if(!bridge)return;
  const alternative=trial?await measure(trial):null;
  const decision=bridge.receive(tick,a,alternative,{
   format,capacity:N,neurons:mainNet.population,weightBytes:mainNet.codes.size,
   bytes:mainNet.bytes+read.size,trialBytes:trial?.bytes??0,maskBytes:mainNet.bits.size,
   connections:E,precisionCounts:Array.from(a.slice(887,891)),sensitive:a[891]
  });
  if(trial&&decision?.finish){
   if(decision.accept){
    mainNet.release();mainNet=trial;
   }else trial.release();
   trial=null;
  }
  if(decision?.tryPopulation)fork(decision.tryPopulation);
 }
 // Pack static initial weights and synthetic test fixtures with the same layout.
 function upload(c,w){
  const src=new Uint32Array(w.buffer),meta=new Uint32Array(E*2),data=new Uint32Array(N*stride);
  const raw=new Float32Array(data.buffer),tmp=new Float32Array(1),tmpBits=new Uint32Array(tmp.buffer);
  function half(x){
   tmp[0]=x;const u=tmpBits[0],sign=(u>>>16)&32768,e=((u>>>23)&255)-127;
   if(e< -14)return sign|Math.round(Math.abs(x)*16777216);
   return sign|(((e+15)<<10)+(((u&8388607)+4096)>>>13));
  }
  const b=format||4,mask=2**b-1;
  for(let i=0;i<E;i++){
   const j=i*4;
   meta[2*i]=src[j]|(src[j+1]<<13)|(({2:0,4:1,8:2,32:0})[b]<<21);
   const v=w[j+2];
   if(b===32){raw[i]=v;meta[2*i+1]=src[j+3];continue;}
   const qv=Math.round(v*mask/2),at=Math.floor(i/K)*stride,shift=i%K*b;
   data[at+(shift>>5)]|=qv<<(shift%32);
   meta[2*i+1]=half(w[j+3])|(half(v-2*qv/mask)<<16);
  }
  setParams(mainNet);
  q.writeBuffer(cells,0,c);q.writeBuffer(edges,0,meta);q.writeBuffer(codes,0,data);
  if(!format){const cmd=dev.createCommandEncoder();dispatch(cmd,'reprofile');q.submit([cmd.finish()]);}
 }
 let seed=42;
 const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const c=new Float32Array(N*8),w=new Float32Array(E*4),u=new Uint32Array(w.buffer);
 const ids=Array.from({length:N},(_,i)=>i);
 for(let i=N-1;i;i--){const j=Math.floor(rand()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}
 for(let i=0;i<N;i++){
  c[ids[i]*8+4]=i<Math.round(N*.8)?.09:-.36;
  const seen=new Set([i]);let sum=0;
  for(let k=0;k<K;k++){
   let j,x,y,z;
   do{
    x=Math.floor(rand()*5)-2;y=Math.floor(rand()*5)-2;z=Math.floor(rand()*5)-2;
    j=(i%32+x+32)%32+32*((Math.floor(i/32)%16+y+16)%16)+512*((Math.floor(i/512)+z+16)%16);
   }while(seen.has(j));
   seen.add(j);const at=4*(i*K+k);u[at]=j;u[at+1]=1+Math.round(14*(Math.hypot(x,y,z)-1)/(Math.sqrt(12)-1));
   w[at+2]=.6+.8*rand();sum+=w[at+2];
  }
  for(let k=0;k<K;k++)w[4*(i*K+k)+2]*=K/sum;
 }
 upload(c,w);
 await publish();render();
 async function frame(){
  if(busy||!running)return;
  busy=true;
  const drive=bridge?bridge.drive():el('drive').selectedIndex,plastic=bridge?bridge.plastic():true;
  for(let k=0;k<10;k++){
   const cmd=dev.createCommandEncoder();
   for(const net of trial?[mainNet,trial]:[mainNet]){
    setParams(net,drive,plastic);
    dispatch(cmd,'integrate',net);dispatch(cmd,'learn',net);
    if((tick+1)%500===0&&plastic)dispatch(cmd,'regulate',net);
    else if((tick+1)%100===0&&!format&&plastic)dispatch(cmd,'reprofile',net);
   }
   tick++;q.submit([cmd.finish()]);
  }
  if(tick%100===0)await publish();
  render();await q.onSubmittedWorkDone();busy=false;
  if(running)requestAnimationFrame(()=>frame().catch(problem));
 }
 if(bridge){
  running=true;frame().catch(problem);
  return ()=>{running=false;dev.destroy();};
 }
 el('status').textContent='Prêt · état initial mesuré';el('run').disabled=false;
 el('run').onclick=async()=>{
  running=!running;el('run').textContent=running?'Pause':'Reprendre';
  el('status').textContent=running?'Simulation en cours':'En pause';
  if(running)frame().catch(fail);else if(!busy)await measure();
 };
}
if(typeof installOrbeGPU==='function')installOrbeGPU(start);
else{el('format').value=new URLSearchParams(location.search).get('bits')||'0';el('format').onchange=()=>location.search='?bits='+el('format').value;el('reset').onclick=()=>location.reload();start().catch(fail);}
