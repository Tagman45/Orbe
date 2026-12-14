'use strict';
const fs=require('node:fs'),path=require('node:path');
const {tokens}=require('../src/config/validate.cjs');
const root=path.join(__dirname,'..');
const serialize=x=>JSON.stringify(x).replace(/</g,'\\u003c').replace(/\u2028/g,'\\u2028').replace(/\u2029/g,'\\u2029');
function build(read){
 const c=Object.fromEntries(['network','faces','modes','precision'].map(k=>[k,JSON.parse(read('config/'+k+'.json'))]));
 const values=tokens(c);
 const expand=s=>s.replace(/@@([a-zA-Z0-9.]+)@@/g,(_,k)=>{if(!(k in values))throw Error('unknown config token '+k);return serialize(values[k]);});
 const result={};
 for(const v of ['stable','adaptive']){
  const runtime=['src/snn/gpu-packed.js.in','src/snn/core-'+v+'.js.in','src/snn/experience.js.in','src/snn/diagnostics.js.in','src/snn/recruitment.js.in','src/prediction/world-v1.js.in','src/geometry/hendecahedron.js.in','src/geometry/readout.js.in','src/prediction/world-v2.js.in','src/telemetry/snapshot-io.js.in','src/geometry/equal-shell.js.in'].map(read).map(expand).join('');
  const ui=['src/geometry/portrait.js.in','src/prediction/live.js.in','src/prediction/competition.js.in','src/ui/capacities.js.in','src/ui/recruitment.js.in','src/ui/'+v+'-shell.js.in','src/prediction/'+v+'-ui.js.in','src/ui/'+v+'-inspector.js.in','src/render/'+v+'-canvas.js.in','src/ui/snapshot-controls.js.in'].map(read).map(expand).join('');
  const shader=read('research/cube.html').split('id="gpu" type="text/plain">')[1].split('</script>')[0];
  const gpu=read('src/ui/gpu.js.in')+'\n;(()=>{const shader='+serialize(shader)+';const installOrbeGPU=start=>mountGPU(start,shader);\n'+read('research/cube.js')+'\n})();';
  const html=read('src/'+v+'.html.in')
   .replace('@@GPU_CONTROLS@@',()=>read('src/ui/gpu.html.in'))
   .replace('@@GROWTH_CSS@@',()=>read('src/ui/growth.css.in')+read('src/ui/face.css.in'))
   .replace('<nav class="orbe-menu"',()=>read('src/ui/face.html.in')+'<nav class="orbe-menu"')
   .replace('@@GROWTH_CONTROLS@@',()=>read('src/ui/growth.html.in'))
   .replace('@@GENESIS_RUNTIME@@',()=>runtime).replace('@@GENESIS_UI@@',()=>gpu+ui);
  if(/@@[a-zA-Z0-9._]+@@/.test(html))throw Error('unresolved token '+v);
  for(const s of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g))new Function(s[1]);
  result[v==='stable'?'index.html':'versions/genesis-adaptive-20261214/index.html']=html;
 }
 return result;
}
module.exports={build};
if(require.main===module){
 for(const [p,s] of Object.entries(build(p=>fs.readFileSync(path.join(root,p),'utf8')))){
  const file=path.join(root,p);
  if(process.argv.includes('--check')){if(fs.readFileSync(file,'utf8')!==s)throw Error('generated HTML out of date: '+p);}
  else fs.writeFileSync(file,s,'utf8');
  console.log((process.argv.includes('--check')?'OK ':'Generated ')+p);
 }
}
