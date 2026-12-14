// Run from the repository root: node tests/orbe-drive.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const runtime = html.match(/<script id="snn-runtime">([\s\S]*?)<\/script>/)[1];
const hud = html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
for (const script of [runtime,hud]) new Function(script); // compile both inline scripts
const ctx = {};
runInNewContext(runtime, ctx);
const S = ctx.GenesisSNN, E = ctx.GenesisExperience, G = ctx.GenesisDiagnostics, M = ctx.GenesisWorld;
const w20 = S.matrix([[0,1],[1,2],[2,0]], Array(20).fill(.1));
const modes = {idle:[.1,0,0,[2,19]]};
const rows = [];
for (const n of [20,80,100,200,300,320,640,1280,2560,5120]) {
  const copies = n/20, w = copies===1?w20:G.expand(w20,copies);
  const a = Array.from({length:copies}, (_,i)=>E.replicaSlot(i,copies));
  assert.equal(a[0],0);
  assert.equal(a.at(-1),Math.min(14,copies-1));
  assert(a.every((v,i)=>!i||v>=a[i-1]));
  if(copies<=15) assert(a.every((v,i)=>v===i));
  let qMax=0, worldMax=0;
  const observe=(measure)=>({...S,step:(a,b,c)=>{
    for (const x of c) measure(x);
    return S.step(a,b,c);
  }});
  const result=E.simulateQuestion('étoile',w,observe(x=>qMax=Math.max(qMax,x)));
  M.observe(w,M.blank(n,S),0,observe(x=>worldMax=Math.max(worldMax,x)),modes);
  assert(qMax<=559,'Question: no unsigned wraparound');
  assert(worldMax<=246,'Fixed idle input must not grow with N');
  assert(result.spikes>0,'Network must still respond to a question');
  rows.push({n,qMax,worldMax,spikes:result.spikes});
}
assert.equal(E.simulateQuestion('',w20,S),null);
assert.equal(G.routeAgent([new Uint32Array(80)]),null);
assert(!hud.includes('configure(best??20'));
console.table(rows);
