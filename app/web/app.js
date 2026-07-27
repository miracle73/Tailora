const form=document.querySelector('#estimate-form'),files=document.querySelector('#photos'),thumbs=document.querySelector('#thumbs'),copy=document.querySelector('#upload-copy'),results=document.querySelector('#results'),empty=document.querySelector('#empty'),list=document.querySelector('#measurement-list'),statusEl=document.querySelector('#status'),error=document.querySelector('#error');
const editor=document.querySelector('#landmark-editor'),stage=document.querySelector('#editor-stage'),editorImage=document.querySelector('#editor-image'),layer=document.querySelector('#landmark-layer');
const verdictEl=document.querySelector('#fit-verdict'),profileEl=document.querySelector('#body-profile');
let output=[],meta={},landmarks=[],originalLandmarks=[],previewUrls=[],bodyProfile={},fitResult={};

files.addEventListener('change',()=>{
  previewUrls.forEach(URL.revokeObjectURL);previewUrls=[];thumbs.innerHTML='';
  [...files.files].slice(0,5).forEach(file=>{const el=document.createElement(file.type.startsWith('video/')?'video':'img'),url=URL.createObjectURL(file);previewUrls.push(url);el.src=url;if(el.tagName==='VIDEO'){el.muted=true;el.controls=true}thumbs.append(el)});
  copy.hidden=files.files.length>0;
});

form.addEventListener('submit',async e=>{
  e.preventDefault();error.hidden=true;
  if(!files.files.length){showError('Please add at least one garment photo or video.');return}
  const button=document.querySelector('#estimate');button.disabled=true;button.querySelector('span').textContent='Checking fit...';statusEl.textContent='Analysing';
  try{
    bodyProfile=estimateBodyProfile(form);
    const body=new FormData();[...files.files].forEach(f=>body.append('files',f));body.append('wearer_height_cm',form.wearer_height_cm.value);body.append('photo_style',form.photo_style.value);body.append('garment_type',form.garment_type.value);if(form.marker_size_cm.value)body.append('marker_size_cm',form.marker_size_cm.value);
    const response=await fetch('/api/estimate',{method:'POST',body}),data=await response.json();if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:(data.detail?.message||'Analysis failed'));
    meta=data;output=data.measurements;fitResult=compareFit(output,bodyProfile,data.garment_type);renderFit();renderMeasurements();
    const segmenter=data.segmentation_provider?.startsWith('segformer:')?'Garment AI':'CV fallback';
    document.querySelector('#summary').innerHTML=`<strong>${title(data.garment_type)} - ${title(data.fit)} fit detected</strong><p>Photo quality ${data.quality_score}/100 - ${data.frames_analysed} frame(s) - ${segmenter}${data.warnings.length?' - '+data.warnings.join('; '):''}</p>`;
    setupLandmarkEditor(data);empty.hidden=true;results.hidden=false;statusEl.textContent=fitResult.label;
  }catch(err){showError(err.message);statusEl.textContent='Needs attention'}
  finally{button.disabled=false;button.querySelector('span').textContent='Check fit'}
});

function estimateBodyProfile(form){
  const height=Number(form.wearer_height_cm.value),weight=Number(form.weight_kg.value),gender=form.gender.value,size=form.usual_size.value;
  const sizeOffset={XS:-12,S:-6,M:0,L:7,XL:15,XXL:24}[size]||0;
  let chest=(gender==='female'?height*.40+weight*.33:height*.43+weight*.34)+sizeOffset;
  let waist=(gender==='female'?height*.31+weight*.37:height*.34+weight*.39)+sizeOffset*.8;
  let shoulder=(gender==='female'?height*.225:height*.25)+sizeOffset*.18;
  let sleeve=height*.355;
  let length=height*(gender==='female'?.39:.40);
  if(form.chest_fit.value==='tight')chest+=5;if(form.chest_fit.value==='loose')chest-=4;
  if(form.waist_fit.value==='tight')waist+=5;if(form.waist_fit.value==='loose')waist-=4;
  if(form.sleeve_fit.value==='short')sleeve+=3;if(form.sleeve_fit.value==='long')sleeve-=3;
  if(form.favorite_chest_cm.value)chest=Number(form.favorite_chest_cm.value)-easeFor(form.fit_preference.value);
  if(form.favorite_sleeve_cm.value)sleeve=Number(form.favorite_sleeve_cm.value);
  return {gender,height,weight,size,preference:form.fit_preference.value,chest:round(chest),waist:round(waist),shoulder:round(shoulder),sleeve:round(sleeve),length:round(length),ease:easeFor(form.fit_preference.value)};
}

function compareFit(measurements,profile,type){
  const value=name=>measurements.find(m=>m.name===name)?.value_cm;
  const chest=value('Chest circumference'),waist=value('Waist circumference'),sleeve=value('Sleeve length'),length=value('Garment length');
  const checks=[];
  if(chest)checks.push(check('Chest',chest-(profile.chest+profile.ease),-4,12));
  if(waist)checks.push(check('Waist',waist-(profile.waist+profile.ease),-4,14));
  if(sleeve)checks.push(check('Sleeve',sleeve-profile.sleeve,-3,5));
  if(length)checks.push(check('Length',length-idealLength(profile,type),-5,10));
  const tight=checks.filter(x=>x.state==='tight'),loose=checks.filter(x=>x.state==='loose');
  let label='Likely fits',tone='good',reason='The garment estimate is close to your profile.';
  if(tight.length){label='Too tight';tone='bad';reason=`${tight.map(x=>x.name).join(', ')} may feel tight or short.`}
  else if(loose.length>=2){label='Too loose';tone='warn';reason=`${loose.map(x=>x.name).join(', ')} may feel oversized.`}
  else if(loose.length){label='Likely relaxed';tone='good';reason=`${loose[0].name} has extra room.`}
  return {label,tone,reason,checks};
}

function check(name,diff,min,max){
  return {name,diff:round(diff),state:diff<min?'tight':diff>max?'loose':'ok'};
}
function easeFor(pref){return pref==='slim'?4:pref==='relaxed'?14:8}
function idealLength(p,type){return type==='dress'?p.height*.55:type==='jacket'?p.height*.43:p.length}
function round(n){return Math.round(n*10)/10}

function renderFit(){
  verdictEl.className=`fit-verdict ${fitResult.tone}`;
  verdictEl.innerHTML=`<b>${fitResult.label}</b><p>${fitResult.reason}</p><div>${fitResult.checks.map(c=>`<span class="${c.state}">${c.name}: ${c.diff>0?'+':''}${c.diff} cm</span>`).join('')}</div>`;
  profileEl.innerHTML=`<h3>Estimated body profile</h3><div><span>Chest/bust <b>${bodyProfile.chest} cm</b></span><span>Waist <b>${bodyProfile.waist} cm</b></span><span>Shoulder <b>${bodyProfile.shoulder} cm</b></span><span>Sleeve <b>${bodyProfile.sleeve} cm</b></span></div>`;
}

function renderMeasurements(){
  list.innerHTML=output.map(m=>`<div class="measurement"><span><b>${m.name}</b><small class="${m.confidence.toLowerCase()}">${m.confidence} confidence - +/-${m.uncertainty_cm} cm</small></span><strong>${m.value_cm} cm</strong></div>`).join('');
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
  const set=(name,value)=>{const item=output.find(x=>x.name===name);if(item&&Number.isFinite(value)){item.value_cm=round(value);item.confidence='Marker adjusted';item.uncertainty_cm=3}};
  if(p.left_armpit&&p.right_armpit)set('Chest circumference',distance(p.left_armpit,p.right_armpit)*2);
  const sleeves=['left','right'].flatMap(side=>{const s=p[`${side}_shoulder`],el=p[`${side}_elbow`],c=p[`${side}_cuff`];return s&&c?[el?distance(s,el)+distance(el,c):distance(s,c)]:[]});if(sleeves.length)set('Sleeve length',sleeves.reduce((a,b)=>a+b)/sleeves.length);
  if(p.collar_center&&(p.left_hem||p.right_hem)){const hs=[p.left_hem,p.right_hem].filter(Boolean),hem={x:hs.reduce((s,x)=>s+x.x,0)/hs.length,y:hs.reduce((s,x)=>s+x.y,0)/hs.length};set('Garment length',distance(p.collar_center,hem))}
  fitResult=compareFit(output,bodyProfile,meta.garment_type);renderFit();renderMeasurements();statusEl.textContent='Points corrected';
}

document.querySelector('#reset-landmarks').addEventListener('click',()=>{landmarks=originalLandmarks.map(p=>({...p}));drawLandmarks()});
window.addEventListener('resize',()=>{if(!editor.hidden)drawLandmarks()});
function showError(message){error.textContent=message;error.hidden=false}function title(s){return s.charAt(0).toUpperCase()+s.slice(1)}
document.querySelector('#download').addEventListener('click',()=>{const rows=['Tailora Fit Check and Garment Measurement Sheet',`Verdict,${fitResult.label}`,`Reason,${fitResult.reason}`,`Garment,${meta.garment_type}`,`Detected fit,${meta.fit}`,`Quality score,${meta.quality_score}`,'','Estimated user body profile','Measurement,Value (cm)',`Chest/bust,${bodyProfile.chest}`,`Waist,${bodyProfile.waist}`,`Shoulder,${bodyProfile.shoulder}`,`Sleeve,${bodyProfile.sleeve}`,'','Uploaded garment measurements','Measurement,Value (cm),Confidence,Uncertainty (cm)',...output.map(m=>`${m.name},${m.value_cm},${m.confidence},${m.uncertainty_cm}`),'','Detected garment markers','Marker,X,Y',...(meta.landmarks||[]).map(p=>`${p.name},${p.x},${p.y}`),'','IMPORTANT: Prototype estimates must be manually verified before purchase or tailoring.'];const blob=new Blob([rows.join('\n')],{type:'text/csv'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='tailora-garment-measurements.csv';a.click();URL.revokeObjectURL(a.href)});
