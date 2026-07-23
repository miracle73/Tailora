const form=document.querySelector('#estimate-form'),files=document.querySelector('#photos'),thumbs=document.querySelector('#thumbs'),copy=document.querySelector('#upload-copy'),results=document.querySelector('#results'),empty=document.querySelector('#empty'),list=document.querySelector('#measurement-list'),statusEl=document.querySelector('#status'),error=document.querySelector('#error');
const editor=document.querySelector('#landmark-editor'),stage=document.querySelector('#editor-stage'),editorImage=document.querySelector('#editor-image'),layer=document.querySelector('#landmark-layer');
let output=[],meta={},landmarks=[],originalLandmarks=[],previewUrls=[];

files.addEventListener('change',()=>{
  previewUrls.forEach(URL.revokeObjectURL);previewUrls=[];thumbs.innerHTML='';
  [...files.files].slice(0,5).forEach(file=>{const el=document.createElement(file.type.startsWith('video/')?'video':'img'),url=URL.createObjectURL(file);previewUrls.push(url);el.src=url;if(el.tagName==='VIDEO'){el.muted=true;el.controls=true}thumbs.append(el)});
  copy.hidden=files.files.length>0;
});

form.addEventListener('submit',async e=>{
  e.preventDefault();error.hidden=true;
  if(!files.files.length){showError('Please add at least one garment photo or video.');return}
  const button=document.querySelector('#estimate');button.disabled=true;button.querySelector('span').textContent='Analysing garment…';statusEl.textContent='Analysing';
  try{
    const body=new FormData();[...files.files].forEach(f=>body.append('files',f));body.append('wearer_height_cm',form.wearer_height_cm.value);body.append('photo_style',form.photo_style.value);body.append('garment_type',form.garment_type.value);if(form.marker_size_cm.value)body.append('marker_size_cm',form.marker_size_cm.value);
    const response=await fetch('/api/estimate',{method:'POST',body}),data=await response.json();if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:(data.detail?.message||'Analysis failed'));
    meta=data;output=data.measurements;renderMeasurements();
    const segmenter=data.segmentation_provider?.startsWith('segformer:')?'Garment AI':'CV fallback';
    document.querySelector('#summary').innerHTML=`<strong>${title(data.garment_type)} · ${title(data.fit)} fit</strong><p>Quality ${data.quality_score}/100 · ${data.frames_analysed} frame(s) · ${segmenter} · ${data.calibration.replace('_',' ')} calibration${data.warnings.length?' · '+data.warnings.join('; '):''}</p>`;
    setupLandmarkEditor(data);empty.hidden=true;results.hidden=false;statusEl.textContent='Review required';
  }catch(err){showError(err.message);statusEl.textContent='Needs attention'}
  finally{button.disabled=false;button.querySelector('span').textContent='Estimate measurements'}
});

function renderMeasurements(){
  list.innerHTML=output.map((m,i)=>`<label class="measurement"><span><b>${m.name}</b><small class="${m.confidence.toLowerCase()}">${m.confidence} confidence · ±${m.uncertainty_cm} cm</small></span><div><input data-i="${i}" value="${m.value_cm}" type="number" step=".1"><em>cm</em></div></label>`).join('');
  list.querySelectorAll('input').forEach(input=>input.addEventListener('input',()=>output[input.dataset.i].value_cm=Number(input.value)));
}

function setupLandmarkEditor(data){
  const first=[...files.files].find(f=>f.type.startsWith('image/'));landmarks=(data.landmarks||[]).map(p=>({...p}));originalLandmarks=landmarks.map(p=>({...p}));
  if(!first||!landmarks.length){editor.hidden=true;return}
  editorImage.src=URL.createObjectURL(first);editor.hidden=false;editorImage.onload=drawLandmarks;
}

const connections=[['left_shoulder','left_elbow'],['left_elbow','left_cuff'],['right_shoulder','right_elbow'],['right_elbow','right_cuff'],['left_armpit','right_armpit'],['left_shoulder','left_hem'],['right_shoulder','right_hem']];
function drawLandmarks(){
  const w=stage.clientWidth,h=stage.clientHeight;layer.setAttribute('viewBox',`0 0 ${w} ${h}`);layer.innerHTML='';const byName=Object.fromEntries(landmarks.map(p=>[p.name,p]));
  connections.forEach(([a,b])=>{if(byName[a]&&byName[b])layer.insertAdjacentHTML('beforeend',`<line class="landmark-line" x1="${byName[a].x*w}" y1="${byName[a].y*h}" x2="${byName[b].x*w}" y2="${byName[b].y*h}"/>`)});
  landmarks.forEach((p,i)=>layer.insertAdjacentHTML('beforeend',`<g><circle class="landmark-point" data-i="${i}" cx="${p.x*w}" cy="${p.y*h}" r="7"/><text class="landmark-label" x="${p.x*w+10}" y="${p.y*h-9}">${p.name.replaceAll('_',' ')}</text></g>`));
  layer.querySelectorAll('.landmark-point').forEach(point=>point.addEventListener('pointerdown',startDrag));
}
function startDrag(e){
  e.preventDefault();const i=Number(e.target.dataset.i),move=ev=>{const rect=layer.getBoundingClientRect();landmarks[i].x=Math.max(0,Math.min(1,(ev.clientX-rect.left)/rect.width));landmarks[i].y=Math.max(0,Math.min(1,(ev.clientY-rect.top)/rect.height));drawLandmarks()};
  const up=()=>{window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',up);recalculateFromLandmarks();drawLandmarks()};window.addEventListener('pointermove',move);window.addEventListener('pointerup',up);
}
function recalculateFromLandmarks(){
  const p=Object.fromEntries(landmarks.map(x=>[x.name,x])),g=meta.geometry;if(!g)return;
  const distance=(a,b)=>Math.hypot((a.x-b.x)*g.image_width,(a.y-b.y)*g.image_height)*g.px_to_cm;
  const set=(name,value)=>{const item=output.find(x=>x.name===name);if(item&&Number.isFinite(value)){item.value_cm=Math.round(value*10)/10;item.confidence='Manual';item.uncertainty_cm=3}};
  if(p.left_armpit&&p.right_armpit)set('Chest circumference',distance(p.left_armpit,p.right_armpit)*2);
  const sleeves=['left','right'].flatMap(side=>{const s=p[`${side}_shoulder`],el=p[`${side}_elbow`],c=p[`${side}_cuff`];return s&&c?[el?distance(s,el)+distance(el,c):distance(s,c)]:[]});if(sleeves.length)set('Sleeve length',sleeves.reduce((a,b)=>a+b)/sleeves.length);
  if(p.collar_center&&(p.left_hem||p.right_hem)){const hs=[p.left_hem,p.right_hem].filter(Boolean),hem={x:hs.reduce((s,x)=>s+x.x,0)/hs.length,y:hs.reduce((s,x)=>s+x.y,0)/hs.length};set('Garment length',distance(p.collar_center,hem))}
  renderMeasurements();statusEl.textContent='Points corrected';
}

document.querySelector('#reset-landmarks').addEventListener('click',()=>{landmarks=originalLandmarks.map(p=>({...p}));drawLandmarks()});
window.addEventListener('resize',()=>{if(!editor.hidden)drawLandmarks()});
function showError(message){error.textContent=message;error.hidden=false}function title(s){return s.charAt(0).toUpperCase()+s.slice(1)}
document.querySelector('#download').addEventListener('click',()=>{const rows=['Tailora Garment Measurement Sheet',`Garment,${meta.garment_type}`,`Detected fit,${meta.fit}`,`Vision provider,${meta.vision_provider}`,`Quality score,${meta.quality_score}`,'Measurement,Value (cm),Confidence,Uncertainty (cm)',...output.map(m=>`${m.name},${m.value_cm},${m.confidence},${m.uncertainty_cm}`),'','IMPORTANT: Computer-vision estimates must be manually verified before tailoring.'];const blob=new Blob([rows.join('\n')],{type:'text/csv'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='tailora-measurements.csv';a.click();URL.revokeObjectURL(a.href)});
