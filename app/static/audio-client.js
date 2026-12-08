export class MicrophoneSession{
 constructor({onState,onMessage,onReady,onStop}){Object.assign(this,{onState,onMessage,onReady,onStop});this.active=false;this.generation=0;}
 async start(){if(this.active)return;this.active=true;const generation=++this.generation;this.onState('Requesting microphone permission');
  try{if(!navigator.mediaDevices?.getUserMedia)throw Error('Microphone requires localhost or HTTPS.');this.stream=await navigator.mediaDevices.getUserMedia({audio:true});if(!this.active||generation!==this.generation){this.stream.getTracks().forEach(t=>t.stop());return;}
   this.context=new AudioContext();await this.context.resume();await this.context.audioWorklet.addModule('/static/audio-worklet.js');if(!this.active||generation!==this.generation){await this.stop();return;}
   this.analyser=this.context.createAnalyser();this.analyser.fftSize=2048;this.source=this.context.createMediaStreamSource(this.stream);this.worklet=new AudioWorkletNode(this.context,'pcm-stream');this.gain=this.context.createGain();this.gain.gain.value=0;this.source.connect(this.analyser);this.source.connect(this.worklet);this.worklet.connect(this.gain).connect(this.context.destination);
   this.queue=[];this.queuedSamples=0;this.busy=false;this.ready=false;this.droppedSamples=0;
   const ws=new WebSocket(`${location.protocol==='https:'?'wss:':'ws:'}//${location.host}/ws/audio`);this.ws=ws;ws.binaryType='arraybuffer';
   ws.onopen=()=>ws.send(JSON.stringify({type:'init',format:'float32le',channels:1,sample_rate:this.context.sampleRate}));
   ws.onmessage=e=>{let msg;try{msg=JSON.parse(e.data);}catch{return;}if(msg.type==='ready'){this.ready=true;this.onState('Collecting audio');}else{this.busy=false;msg.client_roundtrip_ms=performance.now()-this.sentAt;this.onMessage(msg);}this.flush();};
   ws.onerror=()=>{this.onState('Connection error');this.stop(false);};ws.onclose=()=>{if(this.active){this.onState('Connection error');this.stop(false);}};
   this.worklet.port.onmessage=e=>{if(!this.active)return;const x=e.data;this.queue.push(x);this.queuedSamples+=x.length;while(this.queuedSamples>this.context.sampleRate*2){const old=this.queue.shift();this.queuedSamples-=old.length;this.droppedSamples+=old.length;}this.flush();};
   this.onReady(this.analyser,this.context.sampleRate);
  }catch(e){this.onState(e.name==='NotAllowedError'?'Microphone permission denied':e.message);await this.stop(false);}
 }
 flush(){if(!this.ready||this.busy||!this.queue.length||this.ws?.readyState!==WebSocket.OPEN)return;const x=this.queue.shift();this.queuedSamples-=x.length;this.busy=true;this.sentAt=performance.now();this.ws.send(x.buffer);}
 async stop(update=true){this.active=false;this.generation++;if(this.ws){this.ws.onclose=null;this.ws.close();}if(this.worklet){this.worklet.port.onmessage=null;this.worklet.disconnect();}this.source?.disconnect();this.stream?.getTracks().forEach(t=>t.stop());if(this.context&&this.context.state!=='closed')await this.context.close();this.queue=[];this.queuedSamples=0;this.ready=false;this.busy=false;this.onStop?.();if(update)this.onState('Idle');}
}
