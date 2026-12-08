class PCMStream extends AudioWorkletProcessor{
 constructor(){super();this.chunk=new Float32Array(4096);this.offset=0;}
 process(inputs){const channel=inputs[0]?.[0];if(channel){for(let i=0;i<channel.length;i++){this.chunk[this.offset++]=channel[i];if(this.offset===this.chunk.length){this.port.postMessage(this.chunk,[this.chunk.buffer]);this.chunk=new Float32Array(4096);this.offset=0;}}}return true;}
}
registerProcessor('pcm-stream',PCMStream);
