const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;};
const players=[];const percent=x=>(x*100).toFixed(1)+'%';
try{
 const response=await fetch('/api/research/examples');if(!response.ok)throw Error('Examples unavailable ('+response.status+').');const data=await response.json();
 document.querySelector('#method').textContent=data.selection;
 document.querySelector('#calibration').textContent=data.calibration;
 for(const row of data.examples){
  const card=node('article',undefined,'example');card.dataset.case=row.case;const top=node('div',undefined,'top');top.append(node('h2',row.case.replaceAll('_',' ')),node('span',row.correct?'Matches annotation':'Does not match',row.correct?'badge':'badge wrong'));card.append(top);
  const list=node('dl');for(const [term,value] of [['Source annotation',row.true_label],['Model prediction',row.predicted_label],['Raw confidence',percent(row.confidence)],['Calibrated confidence',percent(row.calibrated_confidence)]]){const group=node('div');group.append(node('dt',term),node('dd',value.replaceAll('_',' ')));list.append(group);}card.append(list);
  const play=node('button','Play example');play.type='button';play.setAttribute('aria-label','Play '+row.case);const audio=node('audio');audio.controls=true;audio.preload='none';audio.src='/api/research/examples/'+encodeURIComponent(row.case)+'/audio';audio.setAttribute('aria-label','Recording for '+row.case);const message=node('div','Ready · starts only when you press play','message');message.setAttribute('role','status');players.push(audio);
  play.onclick=async()=>{if(!audio.paused){audio.pause();return;}try{await audio.play();}catch{message.textContent='Playback failed. Please retry or check that the local server is running.';}};
  audio.onplay=()=>{players.forEach(other=>{if(other!==audio)other.pause();});play.textContent='Pause';message.textContent='Playing local recording';};audio.onpause=()=>{play.textContent='Play example';message.textContent=audio.ended?'Finished':'Paused';};audio.onended=()=>{play.textContent='Play example';message.textContent='Finished · press play to listen again';};audio.onerror=()=>{message.textContent='Audio unavailable. The source may have moved or failed validation.';};card.append(play,audio,message);
  const probs=node('div',undefined,'probs');probs.append(node('p','Probabilities · raw / calibrated'));for(const [label,p] of Object.entries(row.probabilities)){const line=node('div',undefined,'prob');line.append(node('span',label.replaceAll('_',' ')),node('span',percent(p)+' / '+percent(row.calibrated_probabilities[label])));probs.append(line);}card.append(probs);document.querySelector('#examples').append(card);
 }
 document.querySelector('#status').textContent=data.examples.length+' saved validation examples · no test recordings';
}catch(error){document.querySelector('#status').textContent=error.message;}
window.addEventListener('pagehide',()=>players.forEach(audio=>{audio.pause();audio.removeAttribute('src');audio.load();}));
