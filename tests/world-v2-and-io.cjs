'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..'),read=p=>fs.readFileSync(path.join(root,p),'utf8'),ctx={setTimeout,clearTimeout};
vm.runInNewContext([...read('index.html').matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)][0][1],ctx);
const {GenesisSNN:S,GenesisDiagnostics:D,GenesisWorld:V1,GenesisWorldV2:V2,GenesisFaceReadout:F,GenesisSnapshotIO:IO}=ctx;
const cfg=JSON.parse(read('config/network.json')),modes=JSON.parse(read('config/modes.json')).profiles;
const w0=S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha);
const results=[];
for(const n of [20,80]){
 const w=n===20?w0:D.expand(w0,n/20),before=JSON.stringify(w);
 let old=V1.blank(n,S),next=V2.blank(n,S);
 for(let t=0;t<24;t++){const a=t%8;old=V1.observe(w,old,a,S,modes);next=V2.observe(w,next,a,S,modes);assert.equal(JSON.stringify(old.raw),JSON.stringify(next.raw));assert.equal(JSON.stringify(old.faces.slice(0,10)),JSON.stringify(next.faces.slice(0,10)));assert.equal(old.faces[10],next.coactivity);}
 for(const M of [V1,V2]){
  const train=[],test=[];for(let k=0;k<36;k++)(k<24?train:test).push(...M.episode(w,k<24?k+1:1001+k-24,S,modes));
  const f=M.fit(train,test);assert(f.valid);assert.equal(f.trainRows,216);assert.equal(f.testRows,108);assert(f.metrics.model<.95*Math.min(f.metrics.blind,f.metrics.persist));
  const expected=test.reduce((sum,row)=>{
   const matches=train.filter(r=>r.action===row.action);
   const mean=row.result.map((_,i)=>matches.reduce((s,r)=>s+r.result[i],0)/matches.length);
   return sum+M.mae(mean,row.result);
  },0)/test.length;
  assert.equal(f.metrics.actionOnly,expected);
  results.push({n,contract:M===V1?'v1':'v2',metrics:f.metrics});
 }
 assert.equal(JSON.stringify(w),before);
}
const obs={schema:2,source:'live',observedAt:1234,rates:Array(11).fill(.25),coactivity:0,groups:F.groups};
const encoded=IO.encode(obs),round=IO.decode(encoded);assert.equal(round.audit.F,11);assert.equal(round.rates[10],.25);assert.equal(IO.encode(round),encoded);
const gpu=IO.decode(IO.encode({...obs,engine:'webgpu-8192',coactivity:null}));
assert.equal(gpu.coactivity,null);assert.equal(gpu.engine,'webgpu-8192');assert.equal(gpu.windowMs,100);
assert.throws(()=>IO.encode({...obs,coactivity:null}));
for(const invalid of [{...obs,rates:[]},{...obs,rates:Array(11).fill(2)},{...obs,source:'external'},{...obs,groups:[]},{...obs,coactivity:-1}])assert.throws(()=>IO.encode(invalid));
for(const invalid of ['{','{"schema":1,"kind":"wrong"}','x'.repeat(100001)])assert.throws(()=>IO.decode(invalid));
console.log(JSON.stringify({results,parityTransitions:48,roundTrip:true,invalidRejected:8},null,2));
