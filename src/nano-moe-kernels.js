import {kernel} from "./nano-mixed-kernels.js";
import {expertDecoder} from "./nano-preserved.js";

// Top-k among resident IDs. Resolve ties by global expert ID, not slot.
export function moeKernels({width,ff,active,total,formats}){
  const shaders={
    route:kernel("R:f Map:u Id:uw Prob:w",`
      var used:array<u32,${active}>;
      var peak=0.;var z=0.;
      for(var r=0u;r<${active}u;r++){
        var best=-3.4e38;var idx=0u;
        for(var j=0u;j<arrayLength(&Map);j++){
          var skip=false;
          for(var a=0u;a<r;a++){skip=skip||used[a]==j;}
          let value=R[Map[j]];
          if(!skip&&(value>best||(value==best&&Map[j]<Map[idx]))){idx=j;best=value;}
        }
        used[r]=idx;Id[r]=idx;
        if(r==0u){peak=best;}
        let v=exp(best-peak);Prob[r]=v;z+=v;
      }
      for(var j=0u;j<${active}u;j++){Prob[j]/=z;}`,"",1),
    moeMix:kernel("X:w D:f Prob:f",`
      var y=0.;
      for(var j=0u;j<${active}u;j++){y+=Prob[j]*D[j*${width}u+i];}
      X[i]+=y;`),
    sharedMix:kernel("X:w D:f G:f","X[i]+=D[i]*sigmoid(G[0]);")
  };
  for(const [j,key] of ["expertGate","expertUp","expertDown"].entries()){
    const down=j===2,cols=down?ff:width,rows=down?width:ff;
    shaders[key]=kernel("W:u X:f Id:u Y:w",`
      let slot=h/${rows}u;
      let base=(Id[slot]*${rows}u+h%${rows}u)*${cols}u;
      var v=0.;
      for(var k=l;k<${cols}u;k+=128u){
        v+=weight(base+k)*X[${down?"slot*"+cols+"u+":" " }k];
      }
      let y=sum128(v,l);
      if(l==0u){Y[h]=y;}`,expertDecoder(formats[j]));
  }
  return shaders;
}
