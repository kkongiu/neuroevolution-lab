function life02(core){
 const range=(a,b)=>Array.from({length:b-a+1},(_,i)=>a+i),layouts={
 original:[range(0,15),range(24,31),range(40,47)],
 near:[range(0,15),range(16,23),range(56,63)],
 distributed:[[0,1,4,5,16,17,20,21,32,33,36,37,48,49,52,53],[10,11,14,15,26,27,30,31],[42,43,46,47,58,59,62,63]]};
 const clip=x=>Math.max(-1,Math.min(1,x)),rows=[],adj=core.graph(64,"2d"),dist={};
 for(const [name,[ins,...outs]] of Object.entries(layouts)){let d=Array(64).fill(Infinity),q=[...ins];for(const i of ins)d[i]=0;for(let i=0;i<q.length;i++)for(const j of adj[q[i]])if(d[j]>d[q[i]]+1){d[j]=d[q[i]]+1;q.push(j)}dist[name]=outs.map(g=>g.map(i=>d[i]))}
 function make(seed,layout,ticks,plastic){
 const brain=core.make(64,"2d",seed,{scales:1,initialEnergy:0}),[ins,...outs]=layouts[layout],init=brain.edges.map(a=>a.map(e=>e.w));
 let motorNonzero=0,nodeNonzero=0,abs=0,calls=0;
 function step(x){let clamp=Array(64).fill(null);x.forEach((v,i)=>{v=clip(v);clamp[ins[2*i]]=Math.abs(v)>=.25?Math.sign(v):0;clamp[ins[2*i+1]]=Math.abs(v)>=.75?Math.sign(v):0});
 for(let k=0;k<ticks;k++)brain.step({clamp,supply:12,mode:"none",plastic,grow:false,freeze:!plastic,normCap:12,reserveActivation:true});
 let y=outs.map(g=>clip(2*g.reduce((a,i)=>a+brain.s[i],0)/8));calls++;motorNonzero+=Number(y.some(v=>v!==0));nodeNonzero+=outs.flat().filter(i=>brain.s[i]!==0).length;abs+=y.reduce((a,v)=>a+Math.abs(v),0);return y}
 function summary(){let s=brain.stats(),maxChange=0;for(let i=0;i<64;i++)for(let j=0;j<brain.edges[i].length;j++)maxChange=Math.max(maxChange,Math.abs(brain.edges[i][j].w-init[i][j]));if(!plastic&&maxChange)throw Error("frozen weights");return{motorFraction:motorNonzero/calls,outputNodeFraction:nodeNonzero/(16*calls),meanAbs:abs/(2*calls),cost:s.cost,audits:s.audits,maxChange}}
 return{step,summary}}
 for(let seed=101;seed<=116;seed++){let rng=core.rng(seed*33211),r=()=>rng()/4294967296;
 const stream=Array.from({length:128},()=>[1,...Array.from({length:3},()=>r()<.65?0:r()),r(),2*r()-1,Number(r()<.1),r()]);
 for(const layout of Object.keys(layouts))for(const ticks of [1,2,4])for(const plastic of [false,true]){const a=make(seed,layout,ticks,plastic);for(const x of stream)a.step(x);
 const b=make(seed,layout,ticks,plastic),c=make(seed,layout,ticks,plastic);let differs=0;for(let t=0;t<4;t++){let x=[...stream[t]],z=[...x];if(!t){x[1]=0;z[1]=1}const u=b.step(x),v=c.step(z);if([...u,...v].some(x=>!Number.isFinite(x)))throw Error('nonfinite');
 differs+=Number(u.some((value,i)=>value!==v[i]));}
 rows.push({seed,layout,ticks,plastic,...a.summary(),counterfactualDifferent:differs})}}
 const summary=[];for(const layout of Object.keys(layouts))for(const ticks of [1,2,4])for(const plastic of [false,true]){const r=rows.filter(x=>x.layout===layout&&x.ticks===ticks&&x.plastic===plastic),avg=k=>r.reduce((s,v)=>s+v[k],0)/r.length;summary.push({layout,ticks,plastic,motorFraction:avg("motorFraction"),outputNodeFraction:avg("outputNodeFraction"),meanAbs:avg("meanAbs"),cost:avg("cost"),counterfactualFraction:avg("counterfactualDifferent")/4,activeSeeds:r.filter(v=>v.motorFraction>0).length})}
 return {dist,rows,summary}
}
console.log(JSON.stringify(life02(require('./bai_f65_core')()),null,2));
