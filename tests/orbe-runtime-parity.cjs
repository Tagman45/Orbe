'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const path=require('node:path');
const root=path.join(__dirname,'..');
const files=['index.html','versions/genesis-adaptive-20261214/index.html'];
function load(file){
  const html=fs.readFileSync(path.join(root,file),'utf8');
  const matches=[...html.matchAll(/<script id="snn-runtime">([\s\S]*?)<\/script>/g)];
  assert.equal(matches.length,1,file+' has exactly one SNN runtime');
  const ctx=vm.createContext({setTimeout,clearTimeout});
  vm.runInContext(matches[0][1],ctx,{filename:file});
  assert.ok(ctx.GenesisSNN&&ctx.GenesisDiagnostics);
  return ctx;
}
const cfg=require('../config/network.json');
const scopes=files.map(load);
const graphs=scopes.map(({GenesisSNN:S})=>S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha));
assert.deepEqual(Array.from(graphs[0]),Array.from(graphs[1]));
let cases=0,spikes=0;
for(const n of [20,100,300,5120]){
  for(const bits of [0,2,4,8]){
    const weights=scopes.map(({GenesisDiagnostics:D},i)=>{
      const w=D.expand(graphs[i],n/20);
      return bits?D.quantize(w,bits):w;
    });
    let states=scopes.map(({GenesisSNN:S})=>S.state0(n));
    let caseSpikes=0;
    for(let t=0;t<96;t++){
      const input=Uint32Array.from({length:n},(_,i)=>t<12?0:((i*97+t*31)%7===0?1350:180));
      states=scopes.map(({GenesisSNN:S},i)=>S.step(weights[i],states[i],input));
      assert.deepEqual(Array.from(states[0]),Array.from(states[1]),'state mismatch: n='+n+' bits='+bits+' t='+t);
      for(let i=2;i<states[0].length;i+=4){caseSpikes+=states[0][i];if(t<12)assert.equal(states[0][i],0,'silence');}
      cases++;
    }
    assert.ok(caseSpikes>0,'non-discriminating stimulus');spikes+=caseSpikes;
  }
}
console.log(JSON.stringify({runtimeParity:true,cases,spikes,files,scope:'same Q10 CPU states; not proof of GPU or UI equivalence'}));
