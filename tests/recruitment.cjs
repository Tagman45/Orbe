'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const ctx={};
vm.runInNewContext(fs.readFileSync(__dirname+'/../index.html','utf8').split('<script id="snn-runtime">')[1].split('</script>')[0],ctx);
const {GenesisSNN:S,GenesisDiagnostics:D,GenesisRecruitment:R}=ctx;
const c=require('../config/network.json');
const base=S.matrix(c.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),c.alpha);
for(const size of [20,80,100,300,5120]){
 const ref=D.expand(base,size/20);
 for(const bits of [2,4,8]){
  const q=D.quantize(ref,bits);
  const peak=Math.max(...D.values(ref)),levels=(1<<bits)-1;
  assert.equal(q.uploadCodes().codes.byteLength,q.payloadBytes);
  assert.ok(q.payloadBytes<=Math.ceil(q.src.length*bits/8)+20);
  assert.ok(!Object.hasOwn(q,'values'));
  for(let i=0;i<size;i++)for(let k=q.row[i];k<q.row[i+1];k++){
   const x=ref.row?ref.values[k]:ref[i*size+q.src[k]];
   const expected=Math.round(Math.max(1,Math.round(x*levels/peak))*peak/levels);
   assert.equal(q.read(Math.floor(i/q.copies),k),expected);
  }
 }
}
const old=Uint32Array.from({length:400},(_,i)=>i);
assert.deepEqual(Array.from(R.transfer(R.transfer(old,320),100)),Array.from(old));
const activity=Array(20).fill(1);
assert.equal(R.demand(activity,1536),1536);
assert.ok(R.demand([1,...Array(19).fill(0)],1536)<1536);
const options={base,target:null,activity,budget:1400,stale:()=>false,wait:async()=>{},now:()=>0};
(async()=>{
 const large=await R.select({...options,minBits:2}),fine=await R.select({...options,minBits:8});
 assert.ok(large.size>fine.size);
 for(const p of [large,fine]){
  assert.ok(p.check.ok&&p.check.effective.payloadBytes<=options.budget);
  const packed=p.check.effective,flat=D.clone(packed);
  const repacked=D.assessMixed(packed,p.bands,S);
  assert.equal(repacked.dis,0);
  assert.equal(repacked.sensitive.length,0);
  const drive=Uint32Array.from({length:p.size},(_,i)=>i%3?310:500);
  let state=S.state0(p.size);
  for(let k=0;k<24;k++){
   const next=S.step(packed,state,drive);
   assert.deepEqual(next,S.step(flat,state,drive));state=next;
  }
 }
 assert.equal(await R.select({...options,minBits:2,stale:()=>true}),null);
 console.log({mixed:large.size,int8:fine.size});
})().catch(err=>{console.error(err);process.exitCode=1;});
