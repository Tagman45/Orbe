const assert=require('node:assert/strict');
require('../src/geometry/equal-shell.js.in');
const eq=globalThis.GenesisEqualShell;
let worst=1;
for(let mask=0;mask<2048;mask++){
 const rates=Array.from({length:11},(_,i)=>(mask>>i)&1);
 const m=eq.balanced(rates);
 assert.equal(m.faces.length,11);
 assert.equal(m.vertices.length,18);
 const radii=m.vertices.map(p=>Math.hypot(...p));
 assert.ok(Math.max(...radii)/Math.min(...radii)<=1.24);
 for(let i=0;i<m.vertices.length;i++)assert.equal(m.faces.filter(f=>f.v.includes(i)).length,3);
 const areas=m.faces.map(f=>f.area);
 worst=Math.max(worst,Math.max(...areas)/Math.min(...areas));
 for(const f of m.faces){
  assert.ok(f.v.length>=3&&f.area>0);
  if(rates[f.i])assert.ok(f.h>eq.mesh.h[f.i]);
  for(const p of [...eq.positions,...m.vertices])
   assert.ok(p.reduce((s,x,i)=>s+x*f.normal[i],0)<=f.h+1e-8);
 }
}
assert.ok(worst<=1.35);
console.log({worst});
