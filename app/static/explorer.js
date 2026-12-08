// Local, explicit playback and append-only reviews; original annotations remain immutable.
const $=id=>document.getElementById(id);
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
let offset=0, selected=null, revision=0, generation=0, initialized=false;
const api=async(path,options)=>{const r=await fetch('/api/explorer/'+path,options);if(!r.ok){const e=await r.json();throw Error(e.detail||r.statusText);}return r.json();};
function option(select,value,label){const n=el('option',label??value.replaceAll('_',' '));n.value=value;select.append(n);}
function audio(id){const n=el('audio');n.controls=true;n.preload='none';n.src='/api/explorer/audio/'+encodeURIComponent(id);return n;}
function metadata(title,data,parent){const d=el('details');d.append(el('summary',title));d.append(el('pre',JSON.stringify(data,null,2)));parent.append(d);}
async function list(){
 const q=new URLSearchParams({offset,limit:20});for(const key of ['dataset','label','status'])if($('ex-'+key).value)q.set(key,$('ex-'+key).value);q.set('conflicts_only',$('ex-conflicts').checked);
 $('ex-count').textContent='Loading recordings…';
 try{const data=await api('samples?'+q);if(!initialized){for(const [key,items] of [['dataset',data.datasets],['label',data.labels],['status',data.statuses]])for(const v of items)option($('ex-'+key),v);for(const v of data.statuses)option($('ex-review-status'),v);initialized=true;}
 $('ex-count').textContent=`${data.total.toLocaleString()} recordings · ${offset+1}–${Math.min(offset+20,data.total)} · held-out test excluded`;
 $('ex-prev').disabled=offset===0;$('ex-next').disabled=offset+20>=data.total;$('ex-list').replaceChildren();
 for(const row of data.items){const b=el('button',undefined,'ex-record');b.type='button';b.append(el('strong',row.normalized_label.replaceAll('_',' ')),el('span',`${row.dataset_name} · ${row.duration_seconds.toFixed(2)} s`,'muted'),el('small',row.conflict?'Conflicting annotation':row.status.replaceAll('_',' '),row.conflict?'ex-warning':'muted'));b.onclick=()=>open(row.sample_id);$('ex-list').append(b);}
 if(!data.items.length)$('ex-list').append(el('p','No recordings match these filters.'));
 }catch(e){$('ex-count').textContent=e.message;}
}
function draw(data){
 const c=$('ex-wave'),ctx=c.getContext('2d');c.width=900;c.height=150;ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#2DD4BF';const peak=Math.max(...data.waveform,1e-8),gain=1/peak;ctx.beginPath();data.waveform.forEach((v,i)=>{const x=i/data.waveform.length*c.width;ctx.moveTo(x,75-v*gain*70);ctx.lineTo(x,75+v*gain*70);});ctx.stroke();
 const s=$('ex-spectrum'),sc=s.getContext('2d'),z=data.spectrogram;s.width=z[0].length;s.height=z.length;const upper=Math.max(...z.flat()),lower=upper-80;const img=sc.createImageData(s.width,s.height);for(let f=0;f<z.length;f++)for(let t=0;t<s.width;t++){const v=Math.max(0,Math.min(1,(z[f][t]-lower)/80));const p=((s.height-1-f)*s.width+t)*4;img.data[p]=Math.round(230*v*v);img.data[p+1]=Math.round(210*v);img.data[p+2]=Math.round(180*v+.15*255*(1-v));img.data[p+3]=255;}sc.putImageData(img,0,0);
 $('ex-format').textContent=`${data.sample_rate.toLocaleString()} Hz · ${data.duration.toFixed(2)} seconds · display-only waveform scale ×${gain.toFixed(1)} · spectrum 0–${data.sample_rate/2} Hz / ${lower.toFixed(0)}…${upper.toFixed(0)} dB`;
 metadata('Pitch, harmonic and level statistics (exploratory)',data.acoustics,$('ex-metadata'));
}
async function open(id){
 const token=++generation;selected=id;$('ex-detail').hidden=false;$('ex-empty').hidden=true;$('ex-heading').textContent='Loading…';$('ex-message').textContent='';
 document.querySelectorAll('#ex-detail audio').forEach(n=>n.pause());
 try{const data=await api('sample/'+encodeURIComponent(id));if(token!==generation)return;const r=data.record;
 $('ex-heading').textContent=r.normalized_label.replaceAll('_',' ');$('ex-subtitle').textContent=`Original: ${r.original_label} · ${r.dataset_name} · ${data.partition.replaceAll('_',' ')}`;
 $('ex-player').replaceChildren(audio(id));$('ex-metadata').replaceChildren();metadata('Source provenance and immutable metadata',r,$('ex-metadata'));if(data.conflict)metadata('Conflicting source annotations — no correction applied',data.conflict,$('ex-metadata'));
 $('ex-comparisons').replaceChildren();
 for(const [title,rows] of [['Duplicate group',data.duplicates.filter(x=>x.sample_id!==id)],['Nearest training recordings',data.neighbors]]){const box=el('section');box.append(el('h3',`${title} (${rows.length})`));if(!rows.length)box.append(el('p','No entries available for this recording.','muted'));for(const n of rows.slice(0,10)){const item=el('div',undefined,'ex-peer');item.append(el('span',`${n.normalized_label} · ${n.dataset_name}${n.distance!==undefined?' · cosine distance '+n.distance.toFixed(3):''}`));item.append(audio(n.sample_id));box.append(item);}$('ex-comparisons').append(box);}
 $('ex-predictions').replaceChildren();if(data.analysis){for(const [model,p] of Object.entries(data.analysis.predictions)){const d=el('details');d.append(el('summary',`${model.replace('controlled_ast_','')} → ${p.predicted_label}`));const table=el('table');const h=el('tr');for(const text of ['Class','Raw','Calibrated'])h.append(el('th',text));table.append(h);for(const label of Object.keys(p.raw_probabilities)){const tr=el('tr');for(const text of [label,(100*p.raw_probabilities[label]).toFixed(1)+'%',(100*p.calibrated_probabilities[label]).toFixed(1)+'%'])tr.append(el('td',text));table.append(tr);}d.append(table,el('p',p.calibration_scope,'muted small'));metadata('Raw logits',p.raw_logits,d);$('ex-predictions').append(d);}}else $('ex-predictions').append(el('p','Saved model comparison is available for the 20 minority-class validation recordings.','muted'));
 const history=data.review_history;const last=history.at(-1);revision=last?.revision||0;$('ex-review-status').value=last?.status||'unreviewed';$('ex-notes').value=last?.notes||'';$('ex-history').replaceChildren();for(const h of history.toReversed())$('ex-history').append(el('p',`v${h.revision} · ${h.created_at} · ${h.status.replaceAll('_',' ')}\n${h.notes}`));
 const viz=await api('visualization/'+encodeURIComponent(id));if(token===generation)draw(viz);
 }catch(e){$('ex-message').textContent=e.message;}
}
$('ex-filters').onsubmit=e=>{e.preventDefault();offset=0;list();};$('ex-prev').onclick=()=>{offset=Math.max(0,offset-20);list();};$('ex-next').onclick=()=>{offset+=20;list();};
$('ex-save').onclick=async()=>{if(!selected)return;$('ex-save').disabled=true;try{await api('review/'+encodeURIComponent(selected),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:$('ex-review-status').value,notes:$('ex-notes').value,expected_revision:revision})});await open(selected);$('ex-message').textContent='Review saved as a new version. Source annotations unchanged.';}catch(e){$('ex-message').textContent=e.message;}finally{$('ex-save').disabled=false;}};
function route(){if(location.hash==='#datasets'&&!initialized)list();if(location.hash!=='#datasets')document.querySelectorAll('#dataset-inspector audio').forEach(n=>n.pause());}window.addEventListener('hashchange',route);route();

$('ex-lookup').onsubmit=e=>{e.preventDefault();open($('ex-sample-id').value.trim());};

// Explicit research-only selection does not change the default live model.
const researchSelect=document.getElementById('research-model-select');
async function loadResearchModels(){try{const r=await fetch('/api/research/models');const data=await r.json();researchSelect.replaceChildren();for(const m of data.models){const o=el('option',`${m.id}${m.ready?'':' — unavailable'}`);o.value=m.id;o.disabled=!m.ready;researchSelect.append(o);}const selected=data.models.find(m=>m.id===researchSelect.value);document.getElementById('research-model-info').textContent=JSON.stringify(selected||data,null,2);researchSelect.onchange=()=>{document.getElementById('research-model-info').textContent=JSON.stringify(data.models.find(m=>m.id===researchSelect.value),null,2);};}catch(e){document.getElementById('research-model-info').textContent=e.message;}}
document.getElementById('research-model-file').onchange=async e=>{const file=e.target.files[0];if(!file)return;const output=document.getElementById('research-model-output');output.textContent='Analyzing locally…';try{const r=await fetch('/api/research/predict?model_id='+encodeURIComponent(researchSelect.value),{method:'POST',body:file});const data=await r.json();output.textContent=JSON.stringify(data,null,2);}catch(error){output.textContent=error.message;}finally{e.target.value='';}};
loadResearchModels();
