"use strict";
// LIFE128 protocol 4bc281dfe8fe4213fb2ee38d8712ec72126de2b1.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
const CONDITIONS={visible:[0,0],noisy:[.2,0],intermittent:[0,.5],combined:[.2,.5],hidden:[0,1]};
function build(src,shared,condition){
 const brainAnchor=" const brain=new Function(";if(shared.split(brainAnchor).length!==2)throw Error("brain anchor");shared=shared.replace(brainAnchor," b=edit(b,\"let prev=0;\",\"let prev=0;const mode=opt.history??\\\"none\\\",events=[0,0],past=[],hn=Array.from({length:25},()=>G.map(()=>0)),hs=Array.from({length:25},()=>G.map(()=>0));\");\n b=edit(b,\"const score=p.map((v,i)=>\",\"const current=events[0]*5+events[1];const key=mode===\\\"one\\\"?events[1]:mode===\\\"lag\\\"?(past.length===16?past[0]:0):current; if(mode===\\\"lag\\\"){past.push(current);if(past.length>16)past.shift();}if(mode!==\\\"none\\\")for(let i=0;i<K;i++){hn[key][i]*=.995;hs[key][i]*=.995;}const pred=mode===\\\"none\\\"||(mode===\\\"lateOff\\\"&&time>1200)?p:p.map((v,i)=>(8*v+hs[key][i])/(8+hn[key][i]));const score=pred.map((v,i)=>\");\n b=edit(b,\"pending={a,id,local,context,experts,p:p[a]};return {a,p:p[a]};\",\"pending={a,id,local,context,experts,p:pred[a],key};return {a,p:pred[a]};\");\n b=edit(b,\"gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;mapper.feedback(a,actual);prev=actual;pending=null;\",\"gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;if(mode!==\\\"none\\\"){hn[pending.key][a]++;hs[pending.key][a]+=y;events[0]=events[1];events[1]=1+2*Number(a!==0)+actual;}mapper.feedback(a,actual);prev=actual;pending=null;\");\n"+brainAnchor);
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
const ARMS=["candidate","candidateFrozen","instinct","stockReflex","failure2","event1","event2","eventLag","eventLateOff"];
const MODES={event1:"one",event2:"two",eventLag:"lag",eventLateOff:"lateOff"};
function options(a,params){return a.startsWith("candidate")?params:MODES[a]?{...params,history:MODES[a]}:null;}
function evaluate(src,shared,selection,condition){
 const {M,L}=build(src,shared,condition),seeds=M.range(32).map(i=>131000+i),ps=["shared","stress"],arms=ARMS;
 M.check(selection.name==="stockHomeo"&&JSON.stringify(selection.params)===JSON.stringify({shape:.5,cost:1,homeo:2,stock:.30}));
 const rows=[];for(const seed of seeds)for(const p of ps)for(const a of arms)rows.push(M.run(L,seed,a,p,2400,options(a,selection.params),a==="candidateFrozen"));
 const out=M.summarize(rows,seeds,ps,arms);out.gates=M.gates(out,"event2",[["fitness_candidate","candidate","fitness",0],["fitness_lag","eventLag","fitness",0],["fitness_failure2","failure2","fitness",0],["survival_failure2","failure2","survival",-.05],["food_failure2","failure2","gross",-.02]]);out.passed=out.gates.every(g=>g.pass);
 return {stage:128,condition,selection,...out};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(evaluate(src.slice(0,5),src[5],JSON.parse(fs.readFileSync(process.argv[2],"utf8")).selected,process.argv[3])));
}
