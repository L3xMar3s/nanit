import {ExpertPolicy} from "./nano-moe-policy.js";

// The three actions use the current mass, a recent window or a running
// average. No expert IDs or absolute model dimensions enter the Q network.
export function features(layer,depth,current,tail,history,n,active){
  let shift=0,repeat=0,peak=0;
  for(let i=0;i<current.length;i++){
    const mean=current[i]/n;
    shift+=Math.abs(mean-tail[i]);
    repeat+=Math.min(history[i],mean);
    peak=Math.max(peak,mean);
  }
  return [1,layer/depth,Math.min(n/32,1),shift/2,repeat,Math.min(1,peak*active)];
}
export function prioritize(action,current,tail,history,n){
  if(action){
    const prior=action===1?tail:history;
    for(let i=0;i<current.length;i++)current[i]+=0.6*n*prior[i];
  }
}
export function update(history,current,n){
  for(let i=0;i<current.length;i++)history[i]=0.65*history[i]+0.35*current[i]/n;
}
export class TeacherPolicy extends ExpertPolicy{
  constructor(plan,checkpoint){
    super(plan,checkpoint);
    this.plan=plan;
  }
  adjust(bank,current,tail,n){
    const history=this.layers[bank.index].freq;
    const state=features(bank.index,this.layers.length,current,tail,history,n,this.plan.active);
    const action=this.choose(state);
    this.stats.actions[action]++;
    const raw=current.slice();
    prioritize(action,current,tail,history,n);
    update(history,raw,n);
    return action;
  }
  rank(bank,ids,top,logits,scores){
    const layer=this.layers[bank.index];
    if(layer.prev&&top.has(layer.prev.prefetched))this.stats.hits++;
    const action=this.adjust(bank,scores,scores.slice(),1);
    layer.prev={action};
    layer.recent.set(scores);
    return {action,best:-1};
  }
}
