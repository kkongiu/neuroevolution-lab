"use strict";
// LIFE131 protocol c56d20005a6d7b1c4c9dbf936fd03e0f8774071a.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
const CONDITIONS={visible:[0,0],noisy:[.2,0],intermittent:[0,.5],combined:[.2,.5],hidden:[0,1]};
function patch(shared,delay,informative){
 const once=(s,a,b)=>{if(s.split(a).length!==2)throw Error("anchor "+a);return s.replace(a,()=>b);};
 const inject=(s,anchor,target,edits)=>once(s,anchor,edits.map(([a,b])=>" "+target+"=edit("+target+","+JSON.stringify(a)+","+JSON.stringify(b)+");\n").join("")+anchor);
 const edits=[
 ["let prev=0;",`let prev=0;const mode=opt.memory??"base",events=[0,0],queue=[],hn=Array.from({length:25},()=>G.map(()=>0)),hs=Array.from({length:25},()=>G.map(()=>0)),tn=Array.from({length:4},()=>G.map(()=>0)),ts=Array.from({length:4},()=>G.map(()=>0)),quality=[[0,0,0],[0,0,0]],utility=[[0,0,0],[0,0,0]],activeExperts=m=>m==="utilityNoTemporal"?[0,1]:[0,1,2];`],
 ["const score=p.map((v,i)=>",`const key=events[0]*5+events[1],tk=queue.length===opt.delay?queue.shift():-1;queue.push(obs.signal);const qkey=Number(obs.stock);if(mode!=="base"){for(let i=0;i<K;i++){hn[key][i]*=.995;hs[key][i]*=.995;if(tk>=0){tn[tk][i]*=.995;ts[tk][i]*=.995;}}}const ep=p.map((v,i)=>(2*v+hs[key][i])/(2+hn[key][i])),tp=tk<0?p:p.map((v,i)=>(2*v+ts[tk][i])/(2+tn[tk][i])),preds=[p,ep,tp],active=mode==="base"?[0]:mode==="event"?[1]:mode==="temporal"?[2]:(mode==="noTemporal"||mode==="utilityNoTemporal")?[0,1]:[0,1,2],mx=Math.max(...active.map(j=>quality[qkey][j])),mw=active.map(j=>mode==="fixed"?1:Math.exp(3*(quality[qkey][j]-mx))),z2=mw.reduce((s,v)=>s+v,0),pred=p.map((_,i)=>active.reduce((s,j,k)=>s+mw[k]*preds[j][i],0)/z2);const score=pred.map((v,i)=>`],
 ["pending={a,id,local,context,experts,p:p[a]};return {a,p:p[a]};","pending={a,id,local,context,experts,p:pred[a],key,tk,qkey,preds,arb};return {a,p:pred[a]};"],
 ["gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;mapper.feedback(a,actual);prev=actual;pending=null;",`gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;if(mode!=="base"){const {key,tk,qkey,preds,arb}=pending;if(arb&&mode!=="uniformPolicy"){const r=clamp(.5+delta,.01,.99)-.5;for(const j of activeExperts(mode)){utility[qkey][j]=clamp(.995*utility[qkey][j]+.08*r*arb.policies[j][a]/arb.prob[a],-4,4);}}hn[key][a]++;hs[key][a]+=y;if(tk>=0){tn[tk][a]++;ts[tk][a]+=y;}for(let j=0;j<3;j++)quality[qkey][j]=.95*quality[qkey][j]+ll(preds[j][a],y);events[0]=events[1];events[1]=1+2*Number(a!==0)+actual;}mapper.feedback(a,actual);prev=actual;pending=null;`]];
 edits.push(["const best=score.map((v,i)=>v===Math.max(...score)?i:-1).filter(i=>i>=0),a=o.explore<opt.explore?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];","let arb=null;const best=score.map((v,i)=>v===Math.max(...score)?i:-1).filter(i=>i>=0);let a;if([\"utility\",\"uniformPolicy\",\"utilityNoTemporal\"].includes(mode)){const js=activeExperts(mode),mx=Math.max(...js.map(j=>utility[qkey][j])),w=js.map(j=>mode===\"uniformPolicy\"?1:Math.exp(utility[qkey][j]-mx)),z=w.reduce((x,v)=>x+v,0),policies={};for(const j of js){const v=preds[j].map((p,i)=>(1-opt.mix)*(p-opt.cost*Number(i!==0)*obs.motion*(1+opt.homeo*Math.max(0,1-obs.energy/20))-opt.stock*Number(i===0&&!obs.stock))+opt.mix*Number(prev?i===0:i!==0)),top=v.map((p,i)=>p===Math.max(...v)?i:-1).filter(i=>i>=0);policies[j]=v.map((_,i)=>top.includes(i)?1/top.length:0);}const prob=G.map((_,i)=>opt.explore/K+(1-opt.explore)*js.reduce((x,j,k)=>x+(.9*w[k]/z+.1/js.length)*policies[j][i],0));check(Math.abs(prob.reduce((x,v)=>x+v,0)-1)<1e-8&&prob.every(v=>v>0));a=K-1;let u=o.tie;for(let i=0;i<K;i++){u-=prob[i];if(u<0){a=i;break;}}arb={policies,prob};}else a=o.explore<opt.explore?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];"]);
 shared=inject(shared," const brain=new Function(","b",edits);
 if(![8,32].includes(delay))throw Error("delay");
 const signalCode="const c=configs[profile],sig=(t,salt)=>{let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+1,0x85ebca6b)^salt)>>>0;x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return ((x^(x>>>16))>>>0);},mask=[3,5,6,9,10,12][sig(0,0x41414141)%6],trueCue=t=>sig(t,0x13572468)%4,seenCue=t=>sig(t,"+(informative?"0x13572468":"0x76543210")+")%4,lag="+delay+",";
 shared=inject(shared," const configs=","e",[["const c=configs[profile],",signalCode],["tape[dst]<(good(dst)?.75:.25)","tape[dst]<(good(dst)?.75:.25)+(t<lag?0:((Number(q.a!==0)===((mask>>trueCue(t-lag))&1))?.20:-.20))"]]);
 return once(shared,"motion:c.motion??.06}","motion:c.motion??.06,signal:seenCue(t)}");
}
function build(src,shared,condition,delay,informative){
 shared=patch(shared,delay,informative);
 const anchor='const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,E.policy);';
 const replacement=`function reflexPolicy(D,seed,name,G,tie,position){
   if(!["stockReflex","failure2","failure1"].includes(name))return E.policy(D,seed,name,G,tie,position);
   let pending=null,fail=0,steps=0;
   return {
     choose(cue,o,obs){
       check(pending===null&&typeof obs.stock==="boolean");
       const K=G.length,stay=obs.stock&&(name==="stockReflex"||fail<(name==="failure2"?2:1));
       const a=o.explore<.10?Math.floor(o.pick*K):stay?0:1+Math.floor(o.tie*(K-1));pending=a;return {a,p:.5};
     },
     feedback(a,y){check(pending===a&&(y===0||y===1));if(a!==0)fail=0;fail=y?0:fail+1;pending=null;steps++;},
     audit(){check(pending===null);return {steps,bank:0,peak:0,evictions:0};}
   };
 }
 const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,reflexPolicy);`;
 if(shared.split(anchor).length!==2)throw Error("anchor");let s=shared.replace(anchor,replacement);
 const [flip,drop]=CONDITIONS[condition],a="stock:stock[a.pos]>0";if(s.split(a).length!==2)throw Error("stock anchor");s=s.replace(a,"stock:(()=>{const u=s=>{let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+1,0x85ebca6b)^Math.imul(i+1,0xc2b2ae35)^s)>>>0;x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return ((x^(x>>>16))>>>0)/4294967296;};return u(0x13579bdf)<DROP?true:Boolean(Number(stock[a.pos]>0)^Number(u(0x2468ace0)<FLIP));})()".replace("DROP",String(drop)).replace("FLIP",String(flip)));
 const M=new Function(s+"\n;return {setup,run,summarize,gates,range,check,avg};")();
 return {M,L:M.setup(src)};
}
const ARMS=["adaptive","fixedBlend","eventOnly","temporalOnly","baseOnly","adaptiveNoTemporal","failure2","utility","uniformPolicy","utilityNoTemporal"];
const modes={adaptive:"adaptive",fixedBlend:"fixed",eventOnly:"event",temporalOnly:"temporal",baseOnly:"base",adaptiveNoTemporal:"noTemporal",utility:"utility",uniformPolicy:"uniformPolicy",utilityNoTemporal:"utilityNoTemporal"};
function opts(a,delay){return modes[a]?{shape:.5,cost:1,homeo:2,stock:.30,explore:.18,memory:modes[a],delay}:null;}
function evaluate(src,shared,condition,delay,informative){const {M,L}=build(src,shared,condition,delay,informative),seeds=M.range(32).map(i=>141000+i),ps=["shared","stress"],rows=[];
 for(const seed of seeds)for(const p of ps)for(const a of ARMS)rows.push(M.run(L,seed,a,p,2400,opts(a,delay)));
 const out=M.summarize(rows,seeds,ps,ARMS);out.ledgers=rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled);M.check(out.ledgers);return {stage:131,condition,delay,informative,...out};}
function combine(results){const avg=a=>a.reduce((s,v)=>s+v,0)/a.length,group=(c,i)=>results.filter(r=>r.condition===c&&r.informative===i);if(results.length!==6||new Set(results.map(r=>r.condition+"/"+r.delay+"/"+r.informative)).size!==6)throw Error("missing runs");const stats=(group,a,b,k)=>{if(group.length!==2)throw Error("delay count");const differences=group[0].seeds.map(seed=>avg(group.map(r=>avg(r.profiles.map(p=>{const x=r.rows.find(v=>v.seed===seed&&v.profile===p&&v.arm===a),y=r.rows.find(v=>v.seed===seed&&v.profile===p&&v.arm===b);return x[k]-y[k];}))))),mean=avg(differences),h=2.040*Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {mean,ci:[mean-h,mean+h],differences};};
const h=group("hidden",true),n=group("hidden",false),gates=["adaptive","uniformPolicy","utilityNoTemporal","temporalOnly"].map(b=>({name:"fitness/"+b,...stats(h,"utility",b,"fitness")}));gates.forEach(g=>g.pass=g.ci[0]>0);const surv=stats(h,"utility","failure2","survival"),neg=stats(n,"utility","eventOnly","fitness");gates.push({name:"survival/failure2",...surv,pass:surv.ci[0]>-.05},{name:"negative/eventOnly",...neg,pass:neg.ci[0]>-.03});
return {stage:131,trials:results.reduce((s,r)=>s+r.trials,0),decisions:results.reduce((s,r)=>s+r.decisions,0),gates,passed:gates.every(g=>g.pass),means:Object.fromEntries([["hiddenPositive",h],["combinedPositive",group("combined",true)],["hiddenNegative",n]].map(([k,rs])=>[k,Object.fromEntries(ARMS.map(a=>[a,Object.fromEntries(["fitness","survival","gross"].map(m=>[m,avg(rs.map(r=>r.means.pooled[a][m]))]))]))]))};}
if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");if(process.argv[2]==="combine")console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));else{const names=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"],src=names.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");console.log(JSON.stringify(evaluate(src.slice(0,5),src[5],process.argv[2],Number(process.argv[3]),process.argv[4]!=="negative")));}}
