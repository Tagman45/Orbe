'use strict';
const check=(x,m)=>{if(!x)throw Error('GENESIS config: '+m);};
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const range=(x,a,b)=>Number.isFinite(x)&&x>=a&&x<=b;
const ids=(a,n)=>Array.isArray(a)&&a.length>0&&a.every(x=>Number.isInteger(x)&&x>=0&&x<n)&&new Set(a).size===a.length;
const color=x=>typeof x==='string'&&/^#[0-9a-f]{6}$/i.test(x);
function tokens(c){
 const {network:n,faces:f,modes:m,precision:p}=c;
 check([n,f,m,p].every(x=>x&&x.schema===1),'schema');
 check(n.capacityCount===20&&n.stride===4&&n.q===1024&&n.stepsPerSecond===24&&n.windowSteps===12&&n.captureSteps===240,'fixed engine contract');
 check(same(n.sizes,[20,80,100,160,200,300,320,640,1280,2560,5120]),'supported sizes');
 check(Array.isArray(n.links)&&n.links.length===20&&n.links.every(a=>Array.isArray(a)&&a.every(x=>Number.isInteger(x)&&x>=1&&x<=20)&&new Set(a).size===a.length),'one-based links');
 check(Array.isArray(n.alpha)&&n.alpha.length===20&&n.alpha.every(x=>range(x,0,1)),'alpha');
 check(Array.isArray(n.colors)&&n.colors.length===20&&n.colors.every(color),'neuron colors');
 check(Array.isArray(f.groups)&&f.groups.length===11&&f.groups.every((g,i)=>g&&g.id==='F'+i&&ids(g.neurons,20)&&color(g.color)),'face ids/membership/colors');
 check(same(f.groups.flatMap(g=>g.neurons).sort((a,b)=>a-b),Array.from({length:20},(_,i)=>i)),'partition');
 check(same(f.groups[10].neurons,[19]),'F10=C20');
 check(ids(f.coactivity?.hubs,20)&&f.coactivity.hubs.length>=2&&f.coactivity.windowSteps===4,'coactivity');
 const keys=['idle','listen','prefill','think','generate','memory','uncertain','tool'];
 check(same(Object.keys(m.profiles||{}),keys)&&same(Object.keys(m.labels||{}),keys),'mode order');
 check(keys.every(k=>{const a=m.profiles[k];return Array.isArray(a)&&a.length===4&&a.slice(0,3).every(x=>range(x,0,1))&&ids(a[3],20)&&typeof m.labels[k]==='string'&&m.labels[k].length>0&&m.labels[k].length<=80;}),'mode profile');
 check(Array.isArray(m.worldLabels)&&m.worldLabels.length===8&&m.worldLabels.every(x=>typeof x==='string'&&x.length>0&&x.length<=80),'world labels');
 check(same(p.formats,['auto','q10',2,4,8])&&same(p.mixed,['FP16','FP8','INT8','INT4','INT2']),'precision');
 return {'network.capacityCount':n.capacityCount,'network.stride':n.stride,'network.q':n.q,'network.stepsPerSecond':n.stepsPerSecond,'network.windowSteps':n.windowSteps,'network.captureSteps':n.captureSteps,'network.sizes':n.sizes,'network.links':n.links,'network.alpha':n.alpha,'network.colors':n.colors,'faces.groups':f.groups.map(g=>g.neurons),'faces.legacyGroups':f.groups.slice(0,10).map(g=>g.neurons),'faces.colors':f.groups.map(g=>g.color),'faces.hubs':f.coactivity.hubs,'modes.profiles':m.profiles,'modes.labels':m.labels,'modes.actions':Object.keys(m.profiles),'modes.worldLabels':m.worldLabels,'precision.formats':p.formats};
}
module.exports={tokens};
