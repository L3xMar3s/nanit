// Online DQN for cache management only. Actions retain recent or frequent
// experts, or prefetch one near-miss for the next step. Required IDs always win.
const actions=3, hidden=12, inputs=6;
function evaluate(net,state){
  const h=net.w.map(row=>Math.tanh(row.reduce((s,w,i)=>s+w*state[i],0)));
  const q=net.v.map(row=>row.reduce((s,w,i)=>s+w*h[i],0));
  return {h,q};
}
export class ExpertPolicy {
  constructor({banks,total},checkpoint=null){
    this.seed=137;
    const weights=(n,m)=>Array.from({length:n},()=>Array.from({length:m},()=>0.4*this.random()-0.2));
    this.net={w:weights(hidden,inputs),v:weights(actions,hidden)};
    if(checkpoint){
      const shape=(rows,n,m)=>Array.isArray(rows)&&rows.length===n&&rows.every(row=>
        Array.isArray(row)&&row.length===m&&row.every(Number.isFinite));
      if(checkpoint.version!==1||!shape(checkpoint.w,hidden,inputs)||!shape(checkpoint.v,actions,hidden))
        throw Error("Invalid expert policy checkpoint");
      this.net=structuredClone({w:checkpoint.w,v:checkpoint.v});
    }
    this.pretrained=!!checkpoint;
    this.target=structuredClone(this.net);
    this.replay=[];
    this.layers=banks.map(()=>({recent:new Float32Array(total),freq:new Float32Array(total)}));
    this.steps=0;
    this.reset();
  }
  random(){
    this.seed=(Math.imul(this.seed,1664525)+1013904223)>>>0;
    return this.seed/4294967296;
  }
  reset(){
    this.stats={pretrained:this.pretrained,updates:0,predictions:0,hits:0,actions:[0,0,0]};
    for(const l of this.layers){
      l.prev=null;l.recent.fill(0);l.freq.fill(0);
    }
  }
  choose(state){
    const {q}=evaluate(this.net,state);
    return q.indexOf(Math.max(...q));
  }
  train(prev,reward,next){
    this.replay[this.steps++%512]={...prev,reward,next};
    for(let k=0;k<4;k++){
      const t=this.replay[Math.floor(this.random()*this.replay.length)];
      const {q,h}=evaluate(this.net,t.state);
      const target=t.reward+(t.next?0.8*Math.max(...evaluate(this.target,t.next).q):0);
      const d=0.01*Math.max(-1,Math.min(1,target-q[t.action]));
      const output=this.net.v[t.action];
      for(let j=0;j<hidden;j++){
        const delta=d*output[j]*(1-h[j]*h[j]);
        output[j]+=d*h[j];
        for(let i=0;i<inputs;i++)this.net.w[j][i]+=delta*t.state[i];
      }
    }
    if(this.steps%64===0)this.target=structuredClone(this.net);
    this.stats.updates++;
  }
  rank(bank,ids,required,logits,scores,decode,asyncMode=false){
    const l=this.layers[bank.index],resident=new Set(ids);
    const prior=asyncMode?l.recent.slice():null;
    let hits=0,peak=-Infinity,best=-1;
    for(let i=0;i<scores.length;i++){
      l.recent[i]*=0.7;l.freq[i]*=0.95;
      if(required.has(i)){
        if(resident.has(i))hits++;
        l.recent[i]=1;l.freq[i]+=scores[i];
        peak=Math.max(peak,logits[i]);
      }else if(!resident.has(i)&&(best<0||logits[i]>logits[best]))best=i;
    }
    const ratio=hits/required.size;
    const state=[1,bank.index/this.layers.length,required.size/ids.length,ratio,
      best<0?0:Math.exp(Math.min(0,logits[best]-peak)),Number(decode)];
    if(l.prev){
      const hit=required.has(l.prev.prefetched);
      if(hit)this.stats.hits++;
      this.train(l.prev,ratio-(l.prev.prefetched>=0&&!hit?1/required.size:0),state);
    }
    const {q}=evaluate(this.net,state);
    let action=this.random()<0.1?Math.floor(this.random()*actions):q.indexOf(Math.max(...q));
    if(action===2&&(!decode||best<0||ids.length<=required.size))action=0;
    // With asynchronous I/O, credit only completed transfers. The worker
    // records those after submission, not when a candidate is proposed.
    const prefetched=!asyncMode&&action===2?best:-1;
    this.stats.actions[action]++;
    if(prefetched>=0)this.stats.predictions++;
    l.prev={state,action,prefetched};
    if(asyncMode){
      // Use the selected retention strategy for admission too. The third
      // action prefers current confidence, without a historical bonus.
      for(let i=0;i<scores.length;i++)if(!resident.has(i)&&required.has(i)){
        if(action===0)scores[i]*=1+prior[i];
        if(action===1)scores[i]*=1+Math.min(2,l.freq[i]);
      }
      return {action,best};
    }
    scores.fill(0);
    for(const i of resident)if(i>=0)scores[i]=1+(action===1?l.freq[i]/(1+l.freq[i]):l.recent[i]);
    if(prefetched>=0)scores[prefetched]=3;
    for(const id of required)scores[id]=4;
  }
}
