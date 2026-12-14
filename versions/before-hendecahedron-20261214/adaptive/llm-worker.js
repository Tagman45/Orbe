/* Optional on-device WebLLM worker. No remote inference endpoint. */
let engine=null,busy=false;
const version='0.2.89';
const model='Qwen2.5-0.5B-Instruct-q4f16_1-MLC';
self.onmessage=async({data:m})=>{
 if(busy||!m||!['load','generate'].includes(m.kind))return;
 busy=true;const id=m.id;
 const send=(kind,extra={})=>self.postMessage({id,kind,...extra});
 try{
  if(m.kind==='load'){
   if(!self.navigator.gpu)throw Error('WebGPU indisponible dans le Worker');
   const adapter=await self.navigator.gpu.requestAdapter();
   if(!adapter)throw Error('Adaptateur WebGPU absent');
   if(!adapter.features.has('shader-f16'))throw Error('shader-f16 absent : profil Q4F16 non compatible');
   const lib=await import('https://esm.sh/@mlc-ai/web-llm@0.2.89?bundle');
   engine=await lib.CreateMLCEngine(model,{initProgressCallback:r=>send('progress',{progress:r.progress,text:r.text})},{context_window_size:512,prefill_chunk_size:128});
   send('loaded',{model,version});
  }else{
   if(!engine)throw Error('Modele non charge');
   const start=performance.now();let first=null,text='',usage=null;
   const stream=await engine.chat.completions.create({messages:[{role:'system',content:'Reponds en francais, brievement. Tu es un modele de langage local, distinct du reseau de spikes. Les mesures fournies sont descriptives. Ne pretends pas connaitre ses pensees.'},{role:'user',content:String(m.prompt).slice(0,1000)}],temperature:.2,max_tokens:64,stream:true,stream_options:{include_usage:true}});
   for await(const part of stream){const s=part.choices?.[0]?.delta?.content||'';if(s){if(first===null)first=performance.now()-start;text+=s;send('chunk',{text});}if(part.usage)usage=part.usage;}
   send('done',{text,firstTextMs:first,elapsedMs:performance.now()-start,tokens:usage?.completion_tokens??null,usage:usage?.extra??null});
  }
 }catch(e){send('error',{text:String(e?.message||e)});}finally{busy=false;}
};
