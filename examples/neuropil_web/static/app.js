'use strict';
const $ = id => document.getElementById(id);
const ctx = $('canvas').getContext('2d');
const axes = {XY:[0,1,2],XZ:[0,2,1],YZ:[2,1,0]};
let info, database, sessionKey, annotations={}, model, rounds=0, current, tileData, labels, probability, draft;
let busy=false, pointer=null, lastPoint, worker, revision=0;
const visited = new Set(), cache = new Map();
function status(s) { $('status').textContent=s; }
function controls() {
  document.querySelectorAll('button,input,select').forEach(el=>el.disabled=busy || !tileData);
  $('suggest').disabled = $('propose').disabled = busy || !rounds || !tileData;
  $('draftControls').hidden = !draft;
}
async function action(fn) {
  if (busy || pointer!==null) return;
  busy=true; controls();
  try { await fn(); } catch(e) { status(e.message); }
  finally { busy=false; controls(); }
}
function geometry(pos) {
  if (!Array.isArray(pos) || pos.length!==4 || !Object.hasOwn(axes,pos[0]) ||
      !pos.slice(1).every(Number.isSafeInteger)) throw Error('Invalid tile coordinates.');
  const [u,v,n]=axes[pos[0]], [,s,c,r]=pos, edge=info.edge;
  if (s<0 || s>=info.size[n] || c<0 || r<0 || c*edge>=info.size[u] || r*edge>=info.size[v])
    throw Error('Choose coordinates within this volume.');
  return [Math.min(edge,info.size[u]-c*edge),Math.min(edge,info.size[v]-r*edge)];
}
async function readTile(pos) {
  const key=JSON.stringify(pos);
  if (cache.has(key)) return cache.get(key);
  const [w,h]=geometry(pos), [view,s,col,row]=pos;
  const query=new URLSearchParams({view,slice:s,col,row});
  const response=await fetch('/api/tile?'+query);
  if (!response.ok) throw Error('Could not stream this tile. Check the volume connection and retry.');
  const raw=new Uint8Array(await response.arrayBuffer());
  if(raw.length!==w*h) throw Error('Incomplete tile.');
  const tile={w,h,raw,features:texture(raw,w,h)};
  if (cache.size>=12) cache.delete(cache.keys().next().value);
  cache.set(key,tile);
  return tile;
}
function defaults(view) {
  const [u,v,n]=axes[view];
  $('section').max=info.size[n]-1;
  $('col').max=Math.ceil(info.size[u]/info.edge)-1;
  $('row').max=Math.ceil(info.size[v]/info.edge)-1;
  for(const id of ['section','col','row']) $(id).value=Math.floor((Number($(id).max)+1)/2);
}
async function openTile(pos) {
  const tile=await readTile(pos);
  tileData=tile; current=pos;
  const key=JSON.stringify(pos);
  visited.add(key);
  labels=annotations[key] ? decode(annotations[key]) : new Uint8Array(tile.raw.length);
  draft=null; $('review').textContent='';
  probability=rounds ? predict(model,tile) : null;
  $('canvas').width=tile.w; $('canvas').height=tile.h;
  $('plane').value=pos[0]; defaults(pos[0]);
  [$('section').value,$('col').value,$('row').value]=pos.slice(1);
  $('location').textContent=pos[0]+' · slice '+pos[1]+' · tile '+pos[2]+', '+pos[3]+' · '+tile.w+' × '+tile.h+' px';
  draw();
}
function draw() {
  const {w,h,raw}=tileData, image=ctx.createImageData(w,h), mode=$('layer').value;
  for(let i=0;i<raw.length;i++) {
    let color=null, alpha=0.45;
    if(mode==='prediction' && probability && probability[i]>=0.5) color=[55,225,147];
    if(mode==='entropy' && probability) { color=[247,184,54]; alpha=0.8*entropy(probability[i])**4; }
    if(mode!=='raw' && labels[i]) { color=labels[i]===1?[0,230,230]:[250,110,54]; alpha=0.76; }
    if(mode!=='raw' && draft && draft[i]) { color=draft[i]===1?[245,70,215]:[121,119,255]; alpha=0.87; }
    for(let k=0;k<3;k++) image.data[i*4+k]=color ? raw[i]*(1-alpha)+color[k]*alpha : raw[i];
    image.data[i*4+3]=255;
  }
  ctx.putImageData(image,0,0);
}
function snapshot() {
  return {format:'moss-web-texture-v1',dataset:sessionKey,annotations,rounds,weights:rounds?weights(model):null};
}
async function persist() {
  if (!database) throw Error('Browser storage unavailable. Download this session to keep it.');
  const data=snapshot();
  await new Promise((resolve,reject)=>{
    const tx=database.transaction('sessions','readwrite'), store=tx.objectStore('sessions');
    const req=store.get(sessionKey);
    req.onsuccess=()=>{
      if ((req.result?.revision || 0)!==revision) { tx.abort(); return; }
      store.put({revision:revision+1,data},sessionKey);
    };
    tx.oncomplete=()=>{revision++;resolve();};
    tx.onabort=()=>reject(Error('Autosave failed or another tab saved. Download your session before reloading.'));
    tx.onerror=()=>reject(Error('Storage full or unavailable. Download your session.'));
  });
}
function applySession(data) {
  if(data.format!=='moss-web-texture-v1' || data.dataset!==sessionKey ||
     !Number.isSafeInteger(data.rounds) || data.rounds<0 || !data.annotations || typeof data.annotations!=='object' ||
     Array.isArray(data.annotations)) throw Error('This session belongs to another volume, scale or model format.');
  for (const [key,value] of Object.entries(data.annotations)) {
    const pos=JSON.parse(key), [w,h]=geometry(pos);
    if(JSON.stringify(pos)!==key || typeof value!=='string' || value.length!==4*Math.ceil(w*h/3))
      throw Error('Invalid annotation dimensions.');
    const a=decode(value);
    if(a.length!==w*h || a.some(v=>v>2)) throw Error('Invalid labels.');
  }
  const next=network();
  try { if(data.rounds) restore(next,data.weights); }
  catch(e){ next.optimizer.dispose();next.dispose();throw e; }
  model.optimizer.dispose();model.dispose();model=next;
  annotations=data.annotations;rounds=data.rounds;
}
function commitLabels() {
  const key=JSON.stringify(current);
  if(labels.some(Boolean)) annotations[key]=encode(labels);
  else delete annotations[key];
}
function paint(event) {
  const rect=$('canvas').getBoundingClientRect(),{w,h}=tileData;
  const x=(event.clientX-rect.left)*w/rect.width,y=(event.clientY-rect.top)*h/rect.height;
  const [sx,sy]=lastPoint || [x,y], steps=Math.max(1,Math.ceil(Math.hypot(x-sx,y-sy)));
  const radius=Number($('radius').value), value=Number(document.querySelector('[name=tool]:checked').value);
  for(let j=1;j<=steps;j++) {
    const cx=sx+(x-sx)*j/steps,cy=sy+(y-sy)*j/steps;
    for(let b=Math.max(0,Math.floor(cy-radius));b<Math.min(h,cy+radius+1);b++)
      for(let a=Math.max(0,Math.floor(cx-radius));a<Math.min(w,cx+radius+1);a++)
        if((a+.5-cx)**2+(b+.5-cy)**2<=radius*radius) labels[b*w+a]=value;
  }
  lastPoint=[x,y];draw();
}
$('canvas').onpointerdown=e=>{
  if(busy || pointer!==null || !tileData || e.button!==0) return;
  if(draft) { status('Apply or discard the draft before painting.'); return; }
  if($('layer').value==='raw') $('layer').value='labels';
  pointer=e.pointerId;lastPoint=null;$('canvas').setPointerCapture(pointer);paint(e);
};
$('canvas').onpointermove=e=>{if(e.pointerId===pointer) paint(e);};
$('canvas').onpointerup=$('canvas').onpointercancel=e=>{
  if(e.pointerId!==pointer) return;
  pointer=null;commitLabels();
  action(async()=>{await persist();status('Brush labels saved in this browser.');});
};
$('plane').onchange=()=>{defaults($('plane').value);$('go').click();};
$('go').onclick=()=>action(async()=>{
  await openTile([$('plane').value,...['section','col','row'].map(k=>$(k).valueAsNumber)]);
  status('Tile ready.');
});
$('radius').oninput=()=>$('rad').textContent=$('radius').value+' px';
$('layer').onchange=draw;
$('train').onclick=()=>action(async()=>{
  status('Training on reviewed pixels…');
  await fit(model,annotations,readTile);
  rounds++;probability=predict(model,tileData);draft=null;$('review').textContent='';
  $('layer').value='prediction';draw();await persist();status('Training round '+rounds+' saved. Green shows predicted neuropil.');
});
$('suggest').onclick=()=>action(async()=>{
  status('Comparing up to eight unseen tiles…');
  const [view]=current,[u,v,n]=axes[view],candidates=new Map();
  for(let i=0;i<80 && candidates.size<8;i++) {
    const rand=max=>Math.floor(Math.random()*max);
    const p=[view,rand(info.size[n]),rand(Math.ceil(info.size[u]/info.edge)),rand(Math.ceil(info.size[v]/info.edge))];
    const k=JSON.stringify(p);
    if(!visited.has(k) && !annotations[k]) candidates.set(k,p);
  }
  let winner, best=-1;
  for(const p of candidates.values()) {
    const prediction=predict(model,await readTile(p));
    const score=prediction.reduce((s,v)=>s+entropy(v),0)/prediction.length;
    if(score>best) { best=score;winner=p; }
  }
  if(!winner) throw Error('No unseen candidate found in this plane.');
  await openTile(winner);$('layer').value='entropy';draw();
  status('Highest mean entropy among '+candidates.size+' sampled tiles: '+best.toFixed(3)+' bits. Amber marks ambiguity.');
});
function pythonDraft(payload) {
  return new Promise((resolve,reject)=>{
    worker ||= new Worker('/python-worker.js');
    const timer=setTimeout(()=>{worker.terminate();worker=null;reject(Error('Browser Python timed out. Try the server method.'));},60000);
    worker.onmessage=({data})=>{clearTimeout(timer);data.error?reject(Error(data.error)):resolve(data);};
    worker.onerror=()=>{clearTimeout(timer);worker.terminate();worker=null;reject(Error('Could not load browser Python. Try the server method.'));};
    worker.postMessage(payload);
  });
}
$('propose').onclick=()=>action(async()=>{
  const mode=$('method').value;status('Preparing a draft…');
  const payload={tile:current,mode,probability:encode(Uint8Array.from(probability,p=>Math.round(255*p))),
    labels:encode(labels),width:tileData.w,height:tileData.h};
  let result;
  if(mode==='python') result=await pythonDraft(payload);
  else {
    const r=await fetch('/api/proposal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    result=await r.json();if(!r.ok) throw Error(result.error);
  }
  const next=decode(result.draft);
  if(next.length!==labels.length) throw Error('Invalid draft dimensions.');
  draft=next.some(Boolean)?next:null;
  $('review').textContent=result.reason;$('layer').value='prediction';draw();
  status(draft?'Check pink additions and violet background strokes.':'Reviewer proposed no changes.');
});
$('accept').onclick=()=>action(async()=>{
  for(let i=0;i<labels.length;i++) if(!labels[i] && draft[i]) labels[i]=draft[i];
  draft=null;commitLabels();draw();await persist();status('Reviewed correction saved. Train when ready.');
});
$('reject').onclick=()=>{draft=null;draw();controls();status('Draft discarded.');};
$('save').onclick=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify(snapshot())],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='moss-neuropil-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('load').onclick=()=>$('file').click();
$('file').onchange=()=>action(async()=>{
  const f=$('file').files[0];$('file').value='';if(!f)return;
  if((rounds || Object.keys(annotations).length) && !confirm('Replace this browser session with the selected file?'))return;
  applySession(JSON.parse(await f.text()));await openTile(current);await persist();status('Restored labels and model weights.');
});
action(async()=>{
  const r=await fetch('/api/info');info=await r.json();if(!r.ok)throw Error(info.error);
  sessionKey=JSON.stringify([info.source,info.scale,info.offset,info.size,info.resolution]);
  await tf.ready();model=network();$('backend').textContent='Training · '+tf.getBackend();
  $('source').textContent=info.source+' · s'+info.scale+' · '+info.size.join(' × ')+' voxels · '+info.resolution.join(' × ')+' nm';
  if(info.judge) $('method').add(new Option('Send tile to '+info.judge,'judge'));
  let saved;
  try {
    database=await new Promise((resolve,reject)=>{
      const req=indexedDB.open('moss-neuropil-web',1);req.onupgradeneeded=()=>req.result.createObjectStore('sessions');
      req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);
    });
    saved=await new Promise((resolve,reject)=>{
      const req=database.transaction('sessions').objectStore('sessions').get(sessionKey);
      req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);
    });
  } catch { database=null; }
  if(saved) { applySession(saved.data);revision=saved.revision; }
  defaults('XY');
  await openTile(['XY',...['section','col','row'].map(k=>$(k).valueAsNumber)]);
  status(database?(saved?'Restored your saved session.':'Ready to paint.'):'Browser storage unavailable. Download to save.');
});
