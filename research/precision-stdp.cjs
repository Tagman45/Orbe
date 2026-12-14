'use strict';
// Diagnostic only. No browser storage, user traces or learned weights are used.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const src=file=>fs.readFileSync(path.join(__dirname,file),'utf8');
const shader=src('cube.html'),runtime=src('cube.js');
const [n,k]=['N','K'].map(id=>Number(shader.match(new RegExp('const '+id+'=([0-9]+)u'))[1]));
assert.ok(runtime.includes('const N='+n+',K='+k+',E=N*K;'));
assert.ok(runtime.includes('cells=buffer(N*32),edges=buffer(E*8),ring=buffer(N*16*4),bits=buffer(N*4)'));
assert.ok(runtime.includes('read=buffer(892*4,')&&runtime.includes('codes=buffer(N*stride*4)'));
assert.ok(shader.includes('.04*prev*fired-.045*a*old'));
assert.ok(shader.includes('let prev=pair.x*exp(-.05)')&&shader.includes('cells[i].post=cells[i].post*exp(-.05)'));
const edges=n*k;
// Historical baseline before slot masks and on-device aggregation. Excludes GPU driver,
// JS copies, transient allocations, device alignment and pipeline overhead.
const buffers={cells:n*32,edges:edges*16,ring:n*16*4,graph:n*1024,
  readback:n*32+edges*16,report:108,uniform:32,reportReadback:108};
const allocated=Object.values(buffers).reduce((a,b)=>a+b,0);
const memory=[32,8,4,2].map(bits=>{
  const weights=edges*bits/8;
  const saving=edges*4-weights;
  return {bits,weights,idealSavingPercent:100*saving/allocated,
    idealSavingWithRepackedReadbackPercent:200*saving/allocated};
});

const profiles=[32,8,4,2,0].map(bits=>{
  const stride=Math.ceil(k*(bits||4)/32);
  const payload=n*stride*4;
  const network=n*32+edges*8+n*16*4+n*4+892*4+32+payload;
  return {format:bits||'mixed',payload,bytes:network+892*4,pairedBytes:2*network+892*4};
});
assert.equal(profiles.at(-1).bytes,2169856);
// Isolate the unconsolidated rule on one excitatory synapse. Eight repeats, 5 ms between
// pre and post, 125 ms between pairs. No feedback or regulate() pass.
function train(order,bits,method,seed){
  const levels=2**bits-1,decay=Math.exp(-.05);
  const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  let w=2/3,residual=0,preTrace=0,postTrace=0;
  for(let t=0;t<1000;t++){
    const arrival=+(t%125===(order==='pre-post'?0:5));
    const fired=+(t%125===(order==='pre-post'?5:0));
    preTrace*=decay;postTrace*=decay;
    const dw=.04*preTrace*fired-.045*arrival*postTrace;
    preTrace+=arrival;postTrace+=fired;
    if(!dw)continue;
    const target=Math.min(2,Math.max(0,w+dw+residual));
    if(method==='continuous'){w=target;continue;}
    const q=target*levels/2;
    const code=method==='stochastic'?Math.floor(q+rand()):Math.round(q);
    w=2*code/levels;
    if(method==='residual')residual=target-w;
  }
  return w;
}
const pairs=['pre-post','post-pre'].map(order=>{
  const reference=train(order,0,'continuous');
  const rows=[8,4,2].map(bits=>{
    const nearest=train(order,bits,'nearest'),residual=train(order,bits,'residual');
    const trials=Array.from({length:1024},(_,i)=>train(order,bits,'stochastic',Math.imul(i+1,2654435761)));
    const mean=f=>trials.reduce((sum,w)=>sum+f(w),0)/trials.length;
    return {bits,nearest,residual,stochasticMean:mean(w=>w),stochasticMAE:mean(w=>Math.abs(w-reference))};
  });
  assert.equal(rows[1].nearest,2/3);
  assert.equal(rows[2].nearest,2/3);
  assert.ok(Math.abs(rows[1].residual-reference)<1/15);
  return {order,reference,rows};
});
console.log(JSON.stringify({n,k,edges,profiles,historical:{buffers,allocated,memory},initial:2/3,pairs},null,2));
