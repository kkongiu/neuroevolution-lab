"use strict";
// LIFE109-118 protocol fc07530f26c42a38bbc4484758129590f46beeff.
const PINS=["f420cd677d9ff69bd3a11b022d1e62fed66a8c62","1978362ebf9f88f2399358158260ef3452d9e7db","aad7baead401c7f0c3702e76a6868cbff298db1b","c203e8af060bbc48fac94ba999f697e290f878ff"];
const range=n=>Array.from({length:n},(_,i)=>i),avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const check=(x,msg="invariant")=>{if(!x)throw Error(msg);};
const near=(a,b)=>Math.abs(a-b)<1e-8;
const ll=(p,y)=>Math.log(y?p:1-p),beta=(n,s)=>(s+1)/(n+2),sigmoid=x=>1/(1+Math.exp(-x));
function setup(source,sensory,consequence,multi){
 const C=new Function(multi+"\n;return {setup,agent};")(),S=C.setup(source,sensory,consequence);
 return {C,S,base:S.old.old.base};
}
// Streaming exact LIFE77 triple-selective arithmetic, chosen outcome only.
function brain(G,tie,mapper){
 const K=G.length,gn=G.map(()=>32),gs=G.map(p=>32*p),sn=gn.slice(),ss=gs.slice(),R=[0,0,0],cache=new Map(),rank=new Map(tie.map((id,i)=>[id,i]));
 let time=0,evictions=0,peak=0,pending=null;
 return {
  choose(cue,o){
   check(pending===null);const id=mapper.assign(cue);check(id>=0&&id<28);time++;
   let b=cache.get(id);if(b)for(let a=0;a<K;a++){b.n[a]*=.995;b.s[a]*=.995;}
   const local=b?b.n.map((n,a)=>beta(n,b.s[a])):G.map(()=>.5),w=b?sigmoid(b.e):1,context=b?local.map((p,a)=>w*p+(1-w)*G[a]):G.slice();
   for(let a=0;a<K;a++){gn[a]*=.998;gs[a]*=.998;}
   const fast=gn.map((n,a)=>beta(n,gs[a])),slow=sn.map((n,a)=>beta(n,ss[a])),experts=[context,fast,slow],m=Math.max(...R),ex=R.map(x=>Math.exp(3*(x-m))),z=ex.reduce((s,v)=>s+v,0),W=ex.map(x=>x/z);
   const p=G.map((_,a)=>experts.reduce((z,x,j)=>z+W[j]*x[a],0));check(p.every(v=>Number.isFinite(v)&&v>0&&v<1));
   const best=p.map((v,i)=>v===Math.max(...p)?i:-1).filter(i=>i>=0),a=o.explore<.10?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];
   pending={a,id,local,context,experts,p:p[a]};return {a,p:p[a]};
  },
  feedback(a,y){
   check(pending&&pending.a===a&&(y===0||y===1));const {id,local,context,experts}=pending;let b=cache.get(id);
   if(!b){if(cache.size>=8){const victim=[...cache.values()].sort((a,b)=>a.log-b.log||rank.get(a.id)-rank.get(b.id))[0];cache.delete(victim.id);evictions++;}b={id,n:G.map(()=>0),s:G.map(()=>0),e:-2,log:0,last:time};cache.set(id,b);peak=Math.max(peak,cache.size);}
   b.log=.95*b.log+.05*(ll(context[a],y)-ll(G[a],y));b.e=Math.max(-12,Math.min(12,.98*b.e+ll(local[a],y)-ll(G[a],y)));b.n[a]++;b.s[a]+=y;b.last=time;
   for(let j=0;j<R.length;j++)R[j]=.95*R[j]+ll(experts[j][a],y);
   gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;mapper.feedback(a,y);pending=null;
  },
  audit(){check(pending===null&&peak<=8);const m=mapper.audit();check(m.feedbackCount===time);return {steps:time,peak,evictions,bank:m.bank};}
 };
}
function policy(D,seed,name,G,tie,position){
 if(name==="instinct"){let prev=0,n=0,pending=null;return {choose(c,o){check(pending===null);const a=o.explore<.1?Math.floor(o.pick*G.length):prev?0:1+Math.floor(o.tie*(G.length-1));pending=a;return {a,p:.5};},feedback(a,y){check(a===pending);prev=y;n++;pending=null;},audit(){check(pending===null);return {steps:n,peak:0,evictions:0,bank:0};}};}
 let m;if(name==="oracle"){let n=0,p=false;m={assign(){check(!p);p=true;return position();},feedback(){check(p);p=false;n++;},audit(){check(!p);return {feedbackCount:n,bank:0};}};}else m=D.C.agent(D.S,seed,name,G);
 return brain(G,tie,m);
}
const arms=["vector","learnedVector","random","unsplit","instinct"],ringArms=[...arms,"oracle"];
function ring(D,seed,name,H=4000){
 const {base}=D,r=base.rng(seed*2579+33),sense=base.rng(seed*7591+13),reward=base.rng(seed*9817+31),rich=new Set(base.shuffle(range(12),r).slice(0,6));
 const codes=base.shuffle(range(64),r).slice(0,12).map(v=>range(6).map(i=>(v>>i)&1)),start=Math.floor(r()*12),tie=base.shuffle(range(28),r),G=[.5,.5,.5];
 let pos=start,food=0,postFood=0,shiftFood=0,brier=0,moves=0,richVisits=0;const seen=new Set([pos]),B=policy(D,seed,name,G,tie,()=>pos);
 for(let t=0;t<H;t++){
   const noise=range(6).map(()=>({drop:sense()<.15,flip:sense()<.12})),potential=range(12).map(()=>reward()),o={explore:reward(),pick:reward(),tie:reward()},post=t>=H/2;
   const cue=codes[pos].map((v,i)=>noise[i].drop?-1:v^Number(noise[i].flip)),{a,p}=B.choose(cue,o),dst=[pos,(pos+11)%12,(pos+1)%12][a],good=rich.has(dst)!==post,y=Number(potential[dst]<(good?.75:.25));
   B.feedback(a,y);moves+=Number(pos!==dst);pos=dst;seen.add(pos);food+=y;postFood+=post?y:0;shiftFood+=post&&t<H/2+128?y:0;richVisits+=Number(good);brier+=(p-y)**2;
 }
 const b=B.audit();check(b.steps===H&&b.bank<=9);return {seed,arm:name,profile:"ring",gross:food/H,post:postFood/(H/2),shift:shiftFood/128,brier:brier/H,richRate:richVisits/H,moveRate:moves/H,visited:seen.size,...b,scheduled:H,survival:1,aliveFraction:1,net:0,foodRate:food/H,harmRate:0};
}
const configs={
 stock:{grid:false,cost:false},energy:{grid:false,cost:true},grid:{grid:true,cost:true},hazard:{grid:true,cost:true,hazards:5},
 mortality:{grid:true,cost:true,hazards:5,mortality:true,initial:8,basal:.08,motion:.10,harm:.5},
 shared:{grid:true,cost:true,hazards:5,mortality:true,initial:8,basal:.08,motion:.10,harm:.5,pop:2},
 stress:{grid:true,cost:true,hazards:7,mortality:true,initial:12,basal:.08,motion:.10,harm:.5,pop:2,refillHi:.055,refillLo:.018}
};
function ecology(D,seed,name,profile,H=2400){
 const c=configs[profile],{base}=D,N=c.grid?25:12,K=c.grid?5:3,P=c.pop||1,G=range(K).map(()=>.5);
 const r=base.rng(seed*2579+33),refill=base.rng(seed*8117+173),potential=base.rng(seed*9817+31),rich=new Set(base.shuffle(range(N),r).slice(0,Math.floor(N/2))),hazards=new Set(base.shuffle(range(N),r).slice(0,c.hazards||0));
 const codes=base.shuffle(range(64),r).slice(0,N).map(v=>range(6).map(i=>(v>>i)&1)),start=base.shuffle(range(N),r).slice(0,P),tie=base.shuffle(range(28),r);
 const stock=range(N).map(i=>rich.has(i)?4:2),initialStock=stock.reduce((s,v)=>s+v,0);
 const A=start.map((pos,i)=>({pos,E:c.initial??40,initial:c.initial??40,alive:true,steps:0,food:0,postFood:0,shiftFood:0,feedback:0,brier:0,moves:0,hits:0,gain:0,cost:0,harm:0,overflow:0,seen:new Set([pos]),sense:base.rng(seed*7591+13+i*991),choice:base.rng(seed*9173+71+i*773)}));
 for(let i=0;i<P;i++)A[i].B=policy(D,seed+i*313,name,G,tie,()=>A[i].pos);
 let supplied=0,consumed=0;
 function dest(pos,a){if(!c.grid)return [pos,(pos+11)%12,(pos+1)%12][a];const x=pos%5,y=Math.floor(pos/5);return [pos,x+5*((y+4)%5),x+5*((y+1)%5),(x+4)%5+5*y,(x+1)%5+5*y][a];}
 for(let t=0;t<H;t++){
   const post=t>=H/2,good=i=>rich.has(i)!==post;
   for(let i=0;i<N;i++){const u=refill();if(u<(good(i)?c.refillHi??.08:c.refillLo??.025)&&stock[i]<4){stock[i]++;supplied++;}}
   const tape=range(N).map(()=>potential()),harmTape=range(N).map(()=>potential()),chosen=[];
   for(let i=0;i<P;i++){
     const a=A[i],noise=range(6).map(()=>({drop:a.sense()<.15,flip:a.sense()<.12})),o={explore:a.choice(),pick:a.choice(),tie:a.choice()};
     if(!a.alive)continue;
     const cue=codes[a.pos].map((v,j)=>noise[j].drop?-1:v^Number(noise[j].flip)),q=a.B.choose(cue,o);chosen.push({i,a:q.a,p:q.p,dst:dest(a.pos,q.a)});
   }
   // simultaneous decisions; alternate priority for contested stock. No agent observes another's choice.
   chosen.sort((a,b)=>((a.i+t)%P)-((b.i+t)%P));
   for(const q of chosen){
     const a=A[q.i],dst=q.dst,move=Number(dst!==a.pos),meal=Number(stock[dst]>0&&tape[dst]<(good(dst)?.75:.25)),hit=Number(hazards.has(dst)&&harmTape[dst]<.25);
     if(meal){stock[dst]--;consumed++;}const y=Number(meal&&!hit);a.B.feedback(q.a,y);a.pos=dst;a.seen.add(dst);a.steps++;a.food+=meal;a.feedback+=y;a.postFood+=post?meal:0;a.shiftFood+=post&&t<H/2+128?meal:0;a.brier+=(q.p-y)**2;a.moves+=move;a.hits+=hit;
     if(c.cost){const gain=.5*meal,cost=(c.basal??.04)+(c.motion??.06)*move,harm=(c.harm??.35)*hit;a.gain+=gain;a.cost+=cost;a.harm+=harm;a.E+=gain-cost-harm;if(a.E>80){a.overflow+=a.E-80;a.E=80;}if(c.mortality&&a.E<=0)a.alive=false;}
   }
   check(stock.every(v=>Number.isInteger(v)&&v>=0&&v<=4),"stock bounds");
 }
 const audit=A.map(a=>a.B.audit()),sum=k=>A.reduce((s,a)=>s+a[k],0),scheduled=H*P,steps=sum("steps"),food=sum("food");
 check(initialStock+supplied-consumed===stock.reduce((s,v)=>s+v,0)&&food===consumed,"stock ledger");
 for(let i=0;i<P;i++){const a=A[i],b=audit[i];check(b.steps===a.steps&&b.peak<=8&&b.bank<=Math.floor(28/K),"brain ledger");check(near(a.E,a.initial+a.gain-a.cost-a.harm-a.overflow),"energy ledger");check(a.alive||a.E<=0,"mortality");}
 return {seed,arm:name,profile,gross:food/scheduled,foodRate:food/scheduled,post:sum("postFood")/(scheduled/2),shift:sum("shiftFood")/(128*P),brier:steps?sum("brier")/steps:0,moveRate:sum("moves")/scheduled,richRate:0,visited:avg(A.map(a=>a.seen.size)),steps,scheduled,survival:A.filter(a=>a.alive).length/P,aliveFraction:steps/scheduled,net:sum("gain")/scheduled-sum("cost")/scheduled-sum("harm")/scheduled-sum("overflow")/scheduled,harmRate:sum("hits")/scheduled,bank:avg(audit.map(b=>b.bank)),peak:Math.max(...audit.map(b=>b.peak)),evictions:audit.reduce((s,b)=>s+b.evictions,0),initialStock,supplied,consumed,finalStock:stock.reduce((s,v)=>s+v,0),gain:sum("gain"),cost:sum("cost"),harm:sum("harm"),overflow:sum("overflow"),energy:sum("E"),feedback:sum("feedback")};
}
const specs={109:[57700,32,["ring"],ringArms],110:[57800,16,["stock"],arms],111:[57900,16,["energy"],arms],112:[58000,16,["grid"],arms],113:[58100,16,["hazard"],arms],115:[58200,16,["hazard"],arms],116:[58300,16,["mortality"],arms],117:[58400,16,["shared"],arms],118:[58500,32,["mortality","shared","stress"],arms]};
function summarize(stage,rows,seeds,profiles,names,equivalence=0){
 const N=seeds.length,metrics=["gross","foodRate","post","shift","brier","moveRate","visited","survival","aliveFraction","net","harmRate","bank","peak","evictions","steps","scheduled"];
 check(rows.length===N*profiles.length*names.length);const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));check(lookup.size===rows.length);
 const means={};for(const p of ["pooled",...profiles])means[p]=Object.fromEntries(names.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p)).map(r=>r[m]))]))]));
 function contrast(a,b,m,ps=profiles){const d=seeds.map(seed=>avg(ps.map(p=>lookup.get(seed+"/"+p+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+b)[m]))),v=avg(d),h=(N===32?2.040:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};for(const a of names)for(const b of names)if(a!==b)comparisons[a+" vs "+b]=Object.fromEntries(["pooled",...profiles].map(p=>[p,Object.fromEntries(["gross","post","shift","survival","aliveFraction","net","harmRate"].map(m=>{const {differences,...stat}=contrast(a,b,m,p==="pooled"?profiles:[p]);return [m,stat];}))]));
 let gates=null;
 const g=(name,b,m,margin)=>({name,control:b,metric:m,margin,...contrast("vector",b,m)});
 if(stage===109)gates=[g("gross_random","random","gross",0),g("gross_unsplit","unsplit","gross",0),g("post_unsplit","unsplit","post",0)].map(x=>({...x,pass:x.ci[0]>x.margin}));
 if(stage===118){gates=[g("food_random","random","gross",0),g("food_unsplit","unsplit","gross",0),g("survival_instinct","instinct","survival",-.05),g("net_unsplit","unsplit","net",-.005),g("food_instinct","instinct","gross",-.02)].map(x=>({...x,pass:x.ci[0]>x.margin}));gates.push({name:"ledgers",pass:rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled)});}
 return {stage,seeds,profiles,arms:names,equivalence,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),scheduled:rows.reduce((s,r)=>s+r.scheduled,0),means,comparisons,gates,passed:gates?gates.every(g=>g.pass):null,rows};
}
function evaluate(stage,source,sensory,consequence,multi,pilot=null,batch=null){
 const D=setup(source,sensory,consequence,multi),[lo,N,profiles,names]=specs[stage],seeds=range(N).map(i=>lo+i).filter((_,i)=>batch===null||Math.floor(i/8)===batch),rows=[];
 let equivalence=0;
 if(stage===109&&batch===null){check(pilot&&pilot.rows.length===64);for(const q of pilot.rows){const r=ring(D,q.seed,q.arm);for(const k of ["gross","post","shift","brier","bank","peak","evictions","richRate","moveRate","visited","steps"])check(near(q[k],r[k]),"ring equivalence "+k+" "+q.seed+" "+q.arm+" "+q[k]+" "+r[k]);equivalence++;}}
 for(const seed of seeds)for(const p of profiles)for(const name of names)rows.push(p==="ring"?ring(D,seed,name):ecology(D,seed,name,p));
 if(batch!==null)return {stage,batch,seeds,profiles,arms:names,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),rows};
 return summarize(stage,rows,seeds,profiles,names,equivalence);
}
function combine(stage,batches){const [lo,N,profiles,names]=specs[stage];batches=batches.slice().sort((a,b)=>a.batch-b.batch);check(batches.length===N/8);for(let i=0;i<batches.length;i++){check(batches[i].batch===i&&JSON.stringify(batches[i].seeds)===JSON.stringify(range(8).map(j=>lo+i*8+j)));check(JSON.stringify(batches[i].profiles)===JSON.stringify(profiles)&&JSON.stringify(batches[i].arms)===JSON.stringify(names));}return summarize(stage,batches.flatMap(b=>b.rows),batches.flatMap(b=>b.seeds),profiles,names);}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js"];
 const src=paths.map((p,i)=>{const s=fs.readFileSync(path.join(__dirname,p),"utf8");check(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex")===PINS[i]);return s;});
 const stage=Number(process.argv[2]);if(process.argv[3]==="combine")console.log(JSON.stringify(combine(stage,process.argv.slice(4).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));else console.log(JSON.stringify(evaluate(stage,...src,stage===109?JSON.parse(fs.readFileSync(process.argv[3],"utf8")):null,process.argv[4]===undefined?null:Number(process.argv[4]))));
}
