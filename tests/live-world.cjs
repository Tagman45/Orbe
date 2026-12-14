const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const ctx={};
vm.runInNewContext(fs.readFileSync(__dirname+'/../src/prediction/live.js.in','utf8'),ctx);
const t=ctx.makeIntervals();
for(let i=0;i<7;i++)t.push([0,0,+[0,2,6].includes(i),0,0,0,+(i===1),0]);
assert.equal(t.read().cv,1/3);
assert.equal(t.read(0,1).cv,1/3);
assert.equal(t.read(1,2).cv,null);
for(let i=0;i<240;i++)t.push(Array(8).fill(0));
assert.equal(t.read().cv,null);
const m=ctx.makeLiveWorld();
for(let i=0;i<120;i++){
 const prior=m.snapshot().next;
 m.observe('idle',Array(11).fill(i%2));
 assert.deepEqual(m.snapshot().last?.prediction??null,prior);
}
assert.ok(m.snapshot().mae<.2);
assert.ok(m.snapshot().mae<m.snapshot().median);
assert.ok(m.snapshot().methods.every(x=>x==='nlms'));
assert.equal(m.snapshot().persist,1);
m.interrupt();
m.observe('idle',Array(11).fill(0));
assert.equal(m.snapshot().last,null);
assert.equal(m.snapshot().count,119);
m.observe('new-mode',Array(11).fill(.25));
assert.equal(m.snapshot().last,null);
assert.ok(m.snapshot().next.every(x=>x===.25));
assert.equal(m.snapshot().count,119);
const read=p=>fs.readFileSync(__dirname+'/../'+p,'utf8');
vm.runInNewContext(read('index.html').split('<script id="snn-runtime">')[1].split('</script>')[0],ctx);
const {GenesisSNN:S,GenesisWorldV2:V,GenesisDiagnostics:D}=ctx;
const cfg=JSON.parse(read('config/network.json')),profiles=JSON.parse(read('config/modes.json')).profiles;
const base=S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha);
for(const n of [20,100]){
 const w=n===20?base:D.expand(base,n/20),model=ctx.makeLiveWorld();
 let env=V.blank(n,S);
 for(const [id,mode] of V.actions.entries()){
  model.interrupt();
  for(let k=0;k<60;k++){
   env=V.observe(w,env,id,S,profiles);
   model.observe(mode,env.faces);
  }
 }
 const {count,mae,persist,linear,median}=model.snapshot();
 assert.equal(count,59*V.actions.length);
 assert.ok(mae<persist&&mae<linear);
 assert.ok(Number.isFinite(median));
 console.log({n,count,mae,persist,linear,median});
}
