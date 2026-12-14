'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/../'+f,'utf8');
const ctx={setTimeout,shape:null,modes:require('../config/modes.json').profiles};
const runtime=read('index.html').split('<script id="snn-runtime">')[1].split('</script>')[0];
vm.runInNewContext(runtime+read('src/prediction/live.js.in')+read('src/prediction/competition.js.in'),ctx);
const {GenesisSNN:S,GenesisDiagnostics:D,GenesisRecruitment:R,GenesisWorldV2:V,GenesisExperience:E}=ctx;
ctx.SNN=S;
const cfg=require('../config/network.json');
const base=S.matrix(cfg.links.flatMap((dst,i)=>dst.map(j=>[i,j-1])),cfg.alpha);
function outcome(before,after,signal){
 const t=ctx.makeWorldTrial(before,after);
 for(let i=0;i<t.length;i++){
  assert.equal(t.result(),null);
  const [a,b]=signal(i);
  t.observe('test',Array(11).fill(a),Array(11).fill(b));
 }
 return t.result();
}
assert.equal(outcome(100,200,i=>[0,0]).accept,false);
assert.equal(outcome(100,200,i=>[.05,.05]).accept,false);
assert.equal(outcome(200,100,i=>[.05,.05]).accept,true);
assert.equal(outcome(200,100,i=>[.05,0]).accept,false);
const retention=E.makeMemory(null);
const q='Pourquoi une étoile brille ?';
const rates=ctx.GenesisFaceReadout.measure(E.simulateQuestion(q,base,S).frames,1);
retention.save(q,'useful','',rates);
assert.equal(retention.guard(base,base,S).ok,true);
const silent={...S,step:()=>S.state0(20)};
assert.equal(retention.guard(base,base,silent).ok,false);
const few=[new Float32Array(80),new Float32Array(80)];
few[0][2]=.001;few[1][13*4+2]=1;
const model=D.loadLearning(null);
const other=Array.from(base).findIndex((x,i)=>x&&i!==260&&i%20!==0);
few[0][4*(other%20)+2]=1;few[1][4*Math.floor(other/20)+2]=1;
const gain=D.learnLinks(base,model,few,1).model.gains[260];
assert.ok(gain>1&&gain<1.0005,'sub-millistep changes survive learning');
(async()=>{
 const votes=[];
 for(const mode of ['listen','think','memory','generate']){
  let env=V.blank(20,S);
  for(let i=0;i<8;i++)env=V.observe(base,env,V.actions.indexOf(mode),S,ctx.modes);
  const before=env.raw.slice();
  const activity=Array.from({length:20},(_,i)=>+ctx.modes[mode][3].includes(i));
  const result=await R.select({base,target:null,activity,budget:1536,minBits:2,
    stale:()=>false,wait:async()=>{},now:()=>0});
  assert.ok(result.check.effective.payloadBytes<=result.allowance);
  const score=await ctx.comparePopulations(base,result.check.effective,env.raw,mode,()=>false);
  assert.deepEqual(before,env.raw);
  assert.equal(score.windows,12);
  if(score.accept)assert.ok(score.candidate<Math.min(score.incumbent,score.median,score.persist));
  votes.push({mode,accepted:score.accept,detected:result.detected.length,drift:score.drift});
 }
 assert.ok(votes.some(x=>x.detected>0));
 assert.ok(votes.some(x=>x.accepted)&&votes.some(x=>!x.accepted));
 console.log(votes);
})().catch(err=>{console.error(err);process.exitCode=1;});
