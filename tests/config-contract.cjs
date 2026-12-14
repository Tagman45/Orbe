'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {tokens}=require('../src/config/validate.cjs');
const {build}=require('../scripts/build-orbe.cjs');
const root=path.join(__dirname,'..'),read=p=>fs.readFileSync(path.join(root,p),'utf8');
const cfg=Object.fromEntries(['network','faces','modes','precision'].map(k=>[k,JSON.parse(read('config/'+k+'.json'))]));
const base=tokens(cfg);assert.equal(base['faces.groups'].length,11);assert.deepEqual(base['faces.groups'][10],[19]);
const bad=[c=>c.faces.groups.pop(),c=>c.faces.groups[0].neurons.push(19),c=>c.faces.groups[10].neurons=[18],c=>c.network.capacityCount=21,c=>c.network.links[0]=[21],c=>c.modes.profiles.idle[0]=2,c=>c.precision.formats.push(16),c=>c.network.q=512,c=>c.faces.groups[0].color='bad'];
for(const mutate of bad){const copy=JSON.parse(JSON.stringify(cfg));mutate(copy);assert.throws(()=>tokens(copy));}
const generated=build(read);assert.deepEqual(generated,build(read));
for(const [p,s] of Object.entries(generated))assert.equal(s,read(p),p+' out of date');
console.log(JSON.stringify({invalidRejected:bad.length,generatedFiles:Object.keys(generated),deterministic:true}));
